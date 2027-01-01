"""Generate test projects for actual foreground groups, simulated Ha and a multirow panorama."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from nightscape.engine.core import Image
from nightscape.engine.geometry import Lens
from nightscape.engine.io import export_image
from nightscape.engine.numerics import box, grid
from nightscape.engine.photometry import angles as celestial_angles
from nightscape.engine.project import Mode, Project, Role
from .generate import landscape, render_stars


def source(project, directory, name, rgb, role=Role.BOTH, **metadata):
    path = directory / (name + '.tif')
    export_image(Image(rgb), path, 32)
    frame, = project.add([path])
    frame.role = role
    frame.metadata.update(metadata)
    return frame


def save(project, directory, name):
    destination = directory / (name + '.nightscape')
    project.save(destination, portable=True)
    return destination


def mask_for(project, directory, frame, sky, name):
    mask = Image(np.repeat(sky[..., None], 3, axis=2), metadata={'scalar': 'mask'}, domain='stretched')
    path = directory / (name + '.png')
    export_image(mask, path)
    project.import_sky_mask(frame.id, path, sky.shape)


def foreground(directory):
    rng = np.random.default_rng(53210)
    height, width = 290, 480
    y, x = np.mgrid[:height, :width]
    signal = .22 + .04 * np.sin(x*.117+y*.049) + .028 * np.sin(x*1.21)*np.sin(y*1.28)
    shadow = .84 + .19*np.sin(x/95)
    texture = np.stack((signal*shadow, signal*1.08, signal*.9), axis=-1).astype('f4')
    sharp, blurred = texture, box(texture, 3)
    focus = Project()
    for index, role in enumerate(('Near', 'Near', 'Far', 'Far')):
        a = x < (width*.48+22*np.sin(y/24))
        conditions = a if role == 'Near' else ~a
        rgb = np.where(conditions[..., None], sharp, blurred)
        rgb += rng.normal(0, .0035, rgb.shape).astype('f4')
        rgb[209:231, 346+9*index:367+9*index] += .15
        frame = source(focus, directory, f'Focus {role} {index + 1}', rgb, Role.FOCUS,
                       exposure=4., iso=800., aperture=2.8, focal_length=35.)
        frame.focus = role
    focus.recipe.mode = Mode.GROUND_ONLY
    focus.recipe.automatic_mask = False
    focus.recipe.foreground = 'Focus'
    focus.recipe.ground_reference = focus.frames[0].id
    save(focus, directory, 'Foreground focus')
    hdr = Project()
    radiance = sharp * (.34 + 4.1*(x/width)**2)[..., None]
    for index, exposure in enumerate((1., .24, 2.5)):
        rgb = np.minimum(radiance*exposure, .999).astype('f4')
        rgb[202:226, 134+13*index:154+13*index] += .12
        source(hdr, directory, f'Exposure {index + 1}', rgb, Role.HDR, exposure=exposure,
               iso=800., aperture=2.8, focal_length=35.)
    hdr.recipe.mode = Mode.GROUND_ONLY
    hdr.recipe.automatic_mask = False
    hdr.recipe.foreground = 'HDR'
    hdr.recipe.ground_reference = hdr.frames[0].id
    save(hdr, directory, 'Foreground HDR')
    np.savez(directory/'foreground-truth.npz', texture=texture, radiance=radiance,
             near=x < (width*.48+22*np.sin(y/24)))


def emission(directory):
    width, height = 535, 330
    base, terrain, sky, stars, points = landscape(width, height)
    rgb = np.where(sky[..., None], render_stars(base, stars, sky.shape, np.eye(3)), terrain)
    x, y = points[..., 0], points[..., 1]
    shape = np.exp(-((x-210)/26)**2 - ((y-110)/19)**2)
    shape += .72 * np.exp(-((x-184)/22)**2 - ((y-125)/13)**2)
    signal = shape * .063 * (1 + .24 * np.sin(x*.18) * np.cos(y*.21))
    continuum = (rgb[..., 0] + rgb[..., 1]) * .5
    narrow = .79 * continuum + signal + .002
    project = Project()
    light = source(project, directory, 'Broadband RGB', rgb, exposure=15., focal_length=24.)
    source(project, directory, 'Simulated Ha 656 nm', np.repeat(narrow[..., None], 3, axis=2), Role.HA,
           exposure=40., filter='Ha 656.3 nm simulated', focal_length=24.)
    project.recipe.adjustments = {'Sky': {'ha_amount': .66}}
    project.recipe.sky_reference = project.recipe.ground_reference = light.id
    root = save(project, directory, 'Registered Ha simulation')
    mask_for(project, directory, light, sky, 'Broadband truth mask')
    project.save(root)
    np.savez(directory/'ha-truth.npz', measured=narrow, continuum=continuum, signal=signal, mask=sky)


def red_nebula(directory):
    y, x = np.mgrid[:248, :357]
    green = .072 + .025*np.sin(x/38) + .017*np.cos(y/31)
    blue = .080 + .021*np.sin(y/26) + .019*np.cos(x/51)
    red = .81*green + .41*blue + .007
    diffuse = .067*np.exp(-((x-132)/36)**2 - ((y-104)/24)**2)
    sky = y < 190 + 12*np.sin(x/30)
    sky[66:86, 231:243] = False
    stars = [(45, 45), (340, 75), (201, 130), (138, 105), (104, 83), (258, 48)]
    rgb = np.stack((red+diffuse, green, blue), axis=2)
    for sx, sy in stars:
        profile = .15*np.exp(-((x-sx)**2+(y-sy)**2)/2)
        rgb += profile[..., None] * [1.42, .85, .65]
    rgb += np.random.default_rng(4).normal(0, .0015, size=rgb.shape)
    rgb[~sky] = [.22, .036, .018]
    points = [[83, 37], [205, 29], [298, 35], [313, 123], [38, 152], [246, 110], [73, 134], [292, 143]]
    project = Project()
    frame = source(project, directory, 'Broadband red-excess fixture', rgb.astype('f4'), exposure=20.)
    project.recipe.adjustments = {'Sky': {'red_emission': .8}}
    root = save(project, directory, 'Broadband red-excess simulation')
    mask_for(project, directory, frame, sky, 'Red-excess sky truth')
    project.save(root)
    np.savez(directory/'red-nebula-truth.npz', diffuse=diffuse, sky=sky, points=points, stars=stars,
             continuum=[.81, .41, .007])
    return root


def camera_rotation(yaw, pitch):
    yaw, pitch = np.deg2rad([yaw, pitch])
    y = np.array([[np.cos(yaw), 0., np.sin(yaw)], [0., 1., 0.], [-np.sin(yaw), 0., np.cos(yaw)]])
    x = np.array([[1., 0., 0.], [0., np.cos(pitch), -np.sin(pitch)], [0., np.sin(pitch), np.cos(pitch)]])
    return y @ x


def optics(directory, projection='Rectilinear'):
    """Build full-frame correspondences and a separate reduced sky sequence with known optics."""
    rng = np.random.default_rng(1451)
    shape = (824, 1132)
    focal, k1, k2 = (538., -.052, .014) if projection == 'Equidistant' else (685., -.07, .024)
    truth = Lens(shape, focal, k1, k2, projection)
    points = rng.uniform((20., 20.), (1112., 804.), (165, 2))
    pose = camera_rotation(-32, 21)
    directions = truth.rays(points) @ pose.T
    measured = points + rng.normal(0, .035, points.shape)
    measured[[23, 72, 124]] += [2.7, -1.7]
    np.savetxt(directory/'Measured stars.csv', np.column_stack((measured, celestial_angles(directions))),
               delimiter=',', header='x,y,ra_deg,dec_deg', comments='', fmt='%.9f')
    levels = rng.uniform(.09, .42, len(points))

    def photograph(shape_, positions, chromatic):
        rgb = np.broadcast_to(np.array([.023, .032, .041], 'f4'), (*shape_, 3)).copy()
        center = (np.asarray(shape_[::-1])-1)*.5
        for (x, y), peak in zip(positions, levels):
            if not (6 < x < shape_[1]-7 and 6 < y < shape_[0]-7):
                continue
            ix, iy = int(round(x)), int(round(y))
            yy, xx = np.ogrid[iy-5:iy+6, ix-5:ix+6]
            direction = (np.array([x, y]) - center) / np.linalg.norm(center)
            shift = direction * np.linalg.norm(direction) * chromatic
            for channel, offset in enumerate((shift, shift*0., -.65*shift)):
                peak_image = peak*np.exp(-((xx-x-offset[0])**2+(yy-y-offset[1])**2)/(2*.98**2))
                rgb[iy-5:iy+6, ix-5:ix+6, channel] += peak_image
        return rgb

    export_image(Image(photograph(shape, points, 0.)), directory/'Calibration field.tif', 32)
    half = (shape[0]//2, shape[1]//2)
    lens = Lens(half, focal*.5, k1, k2, projection)
    project = Project()
    for index, (yaw, pitch) in enumerate(((0, 0), (5.8, -3.4), (10.4, 2.3))):
        orientation = pose @ camera_rotation(yaw, pitch)
        observed = lens.pixels(directions @ orientation)
        source(project, directory, f'Optics sky {index+1}', photograph(half, observed, .45), Role.SKY,
               camera_model='Fixture camera', lens='Fixture wide lens', focal_length=20.)
    project.recipe.mode = Mode.SKY_ONLY
    project.recipe.sky_alignment = 'Camera rotation'
    project.recipe.automatic_mask = False
    project.recipe.focal_pixels = lens.focal
    project.recipe.lens_projection = projection
    root = save(project, directory, 'Measured optics sequence')
    np.savez(directory/'optics-truth.npz', focal=focal, k1=k1, k2=k2, shape=shape,
             seed_field=120. if projection == 'Equidistant' else 77.)
    return root


def sessions(directory):
    """Different exposure, stellar throughput, sky backgrounds, and foreground nights."""
    y, x = np.mgrid[:244, :369]
    stars = np.zeros((*x.shape, 3), 'f4')
    for column, sx in enumerate(range(35, 343, 38)):
        for row, sy in enumerate(range(25, 144, 28)):
            px, py = sx+.31+.11*np.sin(row), sy+.2
            profile = (.17+.022*((column+row)%5))*np.exp(-((x-px)**2+(y-py)**2)/(2*1.02**2))
            stars += profile[..., None]*[1., .91, 1.06]
    project = Project()
    prepared = [
        ('Reference', 'Ridge 1', 15., 1., .04, '2026-08-16T23:20:00-04:00'),
        ('Bright background', 'Ridge 1', 15., 1., .15, '2026-08-17T00:20:00-04:00'),
        ('Reduced throughput', 'Ridge 2', 15., .48, .047, '2026-08-18T23:20:00-04:00'),
        ('Short exposure', 'Ridge 2', 6., 1., .019, '2026-08-19T00:12:00-04:00'),
    ]
    selections = []
    for name, night, exposure, throughput, background, clock in prepared:
        terrain = .08 + .04*np.sin(x/22)*np.cos(y/14)
        ridge = 185 + 9*np.sin(x/32)
        if night == 'Ridge 2':
            terrain += .16
            ridge -= 21
        sky = y < ridge
        light = background*np.array([1.01, .91, 1.13]) + stars * (exposure/15.*throughput)
        scene = np.where(sky[..., None], light, terrain[..., None]*np.array([1., .83, .71]))
        frame = source(project, directory, name, scene.astype('f4'), exposure=exposure, aperture=2.8, iso=1600.,
                       camera_model='Fixture camera', lens='Fixture prime', focal_length=24., filter='Unfiltered',
                       capture_time=clock)
        frame.session = night
        selections.append(sky)
    project.recipe.sky_alignment = 'Fixed'
    project.recipe.method = 'Mean'
    project.recipe.normalize_sky = True
    root = save(project, directory, 'Independent observing nights')
    for frame, selection in zip(project.frames, selections):
        mask_for(project, directory, frame, selection, Path(frame.metadata['source_name']).stem + ' sky truth')
    # These same-pixel terrain controls designate a deliberate common camera layout.
    for frame in project.frames[2:]:
        ground_points = [[x, y, x, y] for x, y in [(30., 215.), (175., 226.), (336., 219.), (265., 236.)]]
        project.recipe.terrain_points[frame.id] = {'target': project.frames[0].id, 'points': ground_points}
    project.save(root)
    return root


def pano(directory, distortion):
    rng = np.random.default_rng(91840)
    height, width, fov = 310, 470, 63.
    focal = (width-1)/2/np.tan(np.deg2rad(fov/2))
    lens = Lens((height, width), focal, distortion, 0.)
    points = grid(0, 0, width, height)
    angles = np.deg2rad(rng.uniform([-51., -36.], [51., 6.], (550, 2)))
    azimuth, elevation = angles.T
    star_rays = np.c_[np.cos(elevation)*np.sin(azimuth), np.sin(elevation), np.cos(elevation)*np.cos(azimuth)]
    star_values = np.c_[rng.uniform(.12, .72, len(angles)), rng.uniform(.63, 1.2, len(angles)),
                        rng.uniform(.7, 1.35, len(angles))]
    project = Project()
    project.recipe.focal_pixels, project.recipe.lens_k1 = focal, distortion
    project.recipe.sky_alignment = 'Camera rotation'
    masks, transforms = [], []
    for index, (yaw, pitch) in enumerate(((-18, 1), (5, 1), (25, 1), (-8, 13), (15, 13))):
        geometry = camera_rotation(yaw, pitch)
        sidereal = camera_rotation(index*.72, index*-.17)
        world = lens.rays(points) @ geometry.T
        longitude = np.arctan2(world[..., 0], world[..., 2])
        altitude = np.arctan2(world[..., 1], np.hypot(world[..., 0], world[..., 2]))
        skyline = .07 + .033*np.sin(longitude*6) + .012*np.sin(longitude*43)
        mask = altitude < skyline
        backdrop = np.array([.019, .024, .045], 'f4') + (np.exp(-np.abs(altitude - .045)*10)[..., None]) * [.036, .018, .011]
        terrain_signal = (.065 + .022*np.sin(longitude*88 + altitude*155)*np.sin(altitude*122-longitude*79)
                          + .011*np.sin(longitude*260)*np.cos(altitude*170) + .019*np.cos(altitude*28+longitude*39))
        terrain = terrain_signal[..., None] * np.array([.9, 1., .83], 'f4')
        moving = (longitude > .14 + index*.003) & (longitude < .19 + index*.003) & (altitude > .17) & (altitude < .25)
        terrain[moving] *= .50
        celestial = backdrop.astype('f4')
        projected = lens.pixels(star_rays @ sidereal.T @ geometry)
        for (px, py), (flux, spread, blue) in zip(projected, star_values):
            if not (0 < px < width-1 and 0 < py < height-1):
                continue
            x, y = round(px), round(py)
            x0, x1, y0, y1 = max(0, x-4), min(width, x+5), max(0, y-4), min(height, y+5)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            highlight = flux*np.exp(-((xx-px)**2+(yy-py)**2)/(2*spread**2))
            celestial[y0:y1, x0:x1] += highlight[..., None]*[1., .93, blue]
        brightness = 1.0 + (index%3)*.065
        rgb = np.where(mask[..., None], celestial, terrain) * brightness
        frame = source(project, directory, f'Panel {index+1:02}', rgb, Role.PANEL, exposure=15., iso=1600., focal_length=24.,
                       capture_time=f'2024-08-12T02:{index*3:02}:00-04:00')
        frame.group = f'Panel {index+1:02}'
        masks.append(mask)
        transforms.append(geometry)
    root = save(project, directory, 'Multirow panorama')
    for frame, mask in zip(project.frames, masks):
        mask_for(project, directory, frame, mask, frame.group + ' ground truth')
    project.save(root)
    np.savez(directory/'panorama-truth.npz', masks=masks, camera_rotations=transforms, stars=star_rays,
             distortion=distortion, fov=fov)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--distortion', type=float, default=0., help='Add known radial distortion to the panorama fixture.')
    args = parser.parse_args()
    for name, generate in [('foreground', foreground), ('emission', emission), ('red-nebula', red_nebula),
                           ('optics', optics), ('sessions', sessions),
                           ('panorama', lambda path: pano(path, args.distortion))]:
        folder = args.directory / name
        folder.mkdir(parents=True, exist_ok=True)
        generate(folder)


if __name__ == '__main__':
    main()
