"""Acceptance tests for image state, geometry, masks, integration and export."""
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixtures.generate import dng, generate
from nightscape.engine.calibration import calibrate
from nightscape.engine.color import profile_bytes
from nightscape.engine.core import Cancelled, Coordinates, Image, Job, ProcessingError, Space, srgb_decode, srgb_encode
from nightscape.engine.edit import astronomical, curve, local_mask, output_geometry, star_signal, tonal
from nightscape.engine.ha import measure_ha
from nightscape.engine.foreground import focus_fuse, hdr_merge
from nightscape.engine.geometry import Lens, Mapping, Stars, detect_stars, sky_fit
from nightscape.engine.integration import Contribution, integrate
from nightscape.engine.io import export_image, load_image, raw_api, read_raw, tiff_field, tiff_file
from nightscape.engine.masks import make_selection, project_mask
from nightscape.engine.mosaic import blend_panels, connected, control_points, point_line
from nightscape.engine.numerics import box, grid, sample
from nightscape.engine.photometry import Catalog, Solution, angles, calibrate_photometry, sky_basis, solve_local_catalog, write_xyls
from nightscape.engine.pipeline import pin_branch, process, render
from nightscape.engine.project import Frame, Mode, Project, Recipe, Role, Stroke, atomic_json, load_project


def card(key, value):
    content = f"'{value}'" if isinstance(value, str) else value
    return f'{key:8}  '[:8] + f'= {content}'


def fixture_wcs(shape, sip=False):
    h, w = shape
    ending = '-SIP' if sip else ''
    terms = [('CTYPE1', 'RA---TAN'+ending), ('CTYPE2', 'DEC--TAN'+ending), ('CRVAL1', 351.),
             ('CRVAL2', 39.), ('CRPIX1', (w+1)/2), ('CRPIX2', (h+1)/2),
             ('CD1_1', -.015), ('CD1_2', .001), ('CD2_1', .001), ('CD2_2', .015), ('RADESYS', 'ICRS')]
    if sip:
        terms += [('A_ORDER', 2), ('B_ORDER', 2), ('A_2_0', .00014), ('B_0_2', -.00017)]
    return [card(key, value) for key, value in terms]


def synthetic_stars(shape, xs, gains=(1., 1., 1.)):
    height, width = shape
    rgb = np.full((height, width, 3), .018, dtype='f4')
    pixels = grid(0, 0, width, height)
    colors = []
    for index, (x, y) in enumerate(xs):
        intensity = .22 + .17 * (index % 5) / 5
        choice = [1 + .38*np.sin(index*.92), 1., 1 + .31*np.cos(index*1.26)]
        colors.append(choice)
        signal = np.exp(-((pixels[..., 0]-x)**2 + (pixels[..., 1]-y)**2)/2.3) * intensity
        rgb += signal[..., None] * (np.asarray(choice) / gains)
    return Image(rgb, coordinates=Coordinates(Space.SKY, 'sky')), np.asarray(colors)


class Formats(unittest.TestCase):
    def test_float_tiff_fits_and_profiled_integer(self):
        samples = np.linspace(-.22, 2.4, 14*17*3, dtype='f4').reshape(14, 17, 3)
        valid = np.ones(samples.shape[:2], bool)
        valid[3, 2] = False
        source = Image(samples, valid, metadata={'wcs': fixture_wcs(samples.shape[:2])})
        with tempfile.TemporaryDirectory() as folder:
            for suffix, bits in (('tif', 32), ('fits', 32), ('tiff', 16)):
                with self.subTest(suffix=suffix):
                    output = Path(folder)/f'Linearity test [32].{suffix}'
                    receipt = export_image(source, output, bits)
                    result = load_image(output)
                    np.testing.assert_equal(result.valid, valid)
                    expected = samples if bits == 32 else np.clip(samples, 0, 1)
                    np.testing.assert_allclose(result.rgb[valid], expected[valid], rtol=0, atol=6e-5)
                    self.assertEqual(receipt['uncovered_pixels'], 1)
                    if suffix == 'fits':
                        self.assertTrue(result.metadata['wcs'])
                    else:
                        self.assertTrue(result.metadata['embedded_icc'])
                        with tiff_file(output, b'r') as (lib, handle):
                            self.assertEqual(tiff_field(lib, handle, 258), bits)
        self.assertGreater(len(profile_bytes('srgb')), 100)

    def test_raw_libraw_fixture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'Bayer fixture.dng'
            dng(path)
            image = read_raw(path, Job())
            self.assertEqual(image.shape, (192, 256))
            self.assertEqual(image.domain, 'linear')
            self.assertTrue(image.valid.all())
            self.assertGreater(np.ptp(image.rgb), .3)
            self.assertGreater(raw_api().libraw_cameraCount(), 500)

    def test_pre_demosaic_sensor_calibration_and_zero_clipping(self):
        from nightscape.engine.sensor import calibrate_sensor, develop_sensor, read_sensor
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'Test Bayer sensor.dng'
            dng(path)
            source = read_sensor(path, Job())
            rgb = develop_sensor(source, Job())
            self.assertEqual(rgb.shape, (192, 256))
            self.assertGreater(rgb.rgb.max(), 1.05)
            self.assertLess(rgb.rgb.min(), 0)
            dark = replace(source, levels=np.full(source.shape, .022, 'f4'))
            bias = replace(source, levels=np.full(source.shape, .006, 'f4'))
            frame = Frame('light', str(path), {}, metadata={'exposure': 15., 'iso': 1600.})
            records = [(dark, Frame('d', str(path), {}, Role.DARK, metadata={'exposure': 15.})),
                       (bias, Frame('b', str(path), {}, Role.BIAS))]
            adjusted = calibrate_sensor(source, frame, records)
            np.testing.assert_allclose(adjusted.levels, source.levels-.022, atol=1.e-7)
            self.assertEqual(adjusted.metadata['calibration_sources'], ['d'])

    def test_atomic_cancel_and_original_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'already.tif'
            image = Image(np.full((12, 13, 3), .42, 'f4'))
            export_image(image, path, 32)
            before = path.read_bytes()
            alias = Path(folder)/'hardlinked.tif'
            alias.hardlink_to(path)
            with self.assertRaisesRegex(ProcessingError, 'source originals'):
                export_image(image, alias, originals=[path])
            job = Job()
            job.cancel.set()
            with self.assertRaises(Cancelled):
                export_image(image, path, 32, job=job)
            self.assertEqual(path.read_bytes(), before)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.coordinates = Coordinates(Space.SKY, 'test')

    def contributions(self, rgb, validity, weights=None, protect=None, transform=None):
        for index, values in enumerate(rgb):
            image = Image(values, validity[index])
            source = str(index)
            yield Contribution(image, Mapping(source, 'test', Space.SKY, transform if transform is not None else np.eye(3)),
                               image.valid, weight=weights[index] if weights is not None else 1.,
                               protect=index == protect)

    def test_noise_rejection_weights_and_coverage(self):
        rng = np.random.default_rng(4723)
        noise, count = .025, 16
        rgb = (.22 + rng.normal(0, noise, (count, 96, 104, 3))).astype('f4')
        validity = np.ones(rgb.shape[:3], bool)
        validity[:8, :, :31] = False
        validity[:, 18:21, 18:22] = False
        sources = list(self.contributions(rgb, validity))
        result = integrate(sources, rgb.shape[1:3], self.coordinates, 'Mean', 32, Job(), 'noise')
        full = result.image.rgb[:, 40:, 1].std()
        half = result.image.rgb[:, :12, 1].std()
        self.assertAlmostEqual(full / noise, 1/math.sqrt(count), delta=.018)
        self.assertAlmostEqual(half / noise, 1/math.sqrt(count//2), delta=.029)
        self.assertFalse(result.image.valid[19, 19])
        self.assertEqual(result.effective[8, 7], 8.)
        self.assertEqual(result.effective[8, 71], 16.)
        rgb[4, 55, 56] = 1.8
        standard = integrate(list(self.contributions(rgb, validity)), rgb.shape[1:3], self.coordinates,
                             'Robust mean', 32, Job(), 'rejection')
        protected = integrate(list(self.contributions(rgb, validity, protect=4)), rgb.shape[1:3], self.coordinates,
                              'Robust mean', 32, Job(), 'meteor')
        self.assertEqual(standard.rejection_by_frame['4'], 1)
        self.assertEqual(protected.rejection_by_frame['4'], 0)
        self.assertGreater(protected.image.rgb[55, 56].mean(), .29)
        weighted = integrate(list(self.contributions(rgb[:2], validity[:2], [1., 3.])), rgb.shape[1:3],
                             self.coordinates, 'Mean', 32, Job(), 'weighted')
        self.assertAlmostEqual(weighted.effective[30, 52], 1.6, places=5)

    def test_tiling_preserves_subpixel_coverage(self):
        rng = np.random.default_rng(98)
        source = rng.uniform(-.05, 1.5, (140, 168, 3)).astype('f4')
        validity = np.ones(source.shape[:2], bool)
        validity[56:59, 44:50] = False
        transform = np.array([[1., 0., .38], [0., 1., -.28], [0., 0., 1.]])
        points = grid(0, 0, source.shape[1], source.shape[0])
        expected, good = sample(source, Mapping('0', 'test', Space.SKY, transform).map(points, inverse=True), validity)
        result = integrate(list(self.contributions([source], [validity], transform=transform)), source.shape[:2],
                           self.coordinates, 'Mean', 32, Job(), 'sampling')
        np.testing.assert_array_equal(result.image.valid, good)
        np.testing.assert_allclose(result.image.rgb[good], expected[good], atol=2.e-7)
        self.assertFalse(good[57, 47])

    def test_checkpoint_resume_yields_the_same_product(self):
        shape = (960, 1070)
        data = np.full((*shape, 3), .143, 'f4')
        valid = np.ones(shape, bool)
        source = Image(data, valid)
        sources = [Contribution(source, Mapping(str(index), 'test', Space.SKY), valid) for index in range(40)]
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            cancel = Job()
            def stop(message, fraction):
                if fraction > .12:
                    cancel.cancel.set()
            cancel.progress = stop
            with self.assertRaises(Cancelled):
                integrate(sources, shape, self.coordinates, 'Mean', 32, cancel, 'checkpoint', base, 'e'*64)
            stamp = json.loads((base / ('integration-'+'e'*64)/'resume.json').read_text())
            self.assertGreater(stamp['row'], 0)
            self.assertLess(stamp['row'], shape[0])
            messages = []
            job = Job(progress=lambda message, _: messages.append(message))
            result = integrate(sources, shape, self.coordinates, 'Mean', 32, job, 'checkpoint', base, 'e'*64)
            self.assertTrue(any(message.startswith('Resuming') for message in messages))
            np.testing.assert_array_equal(result.image.rgb, data)
            self.assertEqual(float(result.effective[500, 500]), 40.)


class GeometryAndProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.project = generate(cls.root, 650, 410, 6)
        cls.truth = dict(np.load(cls.root/'truth.npz'))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def fresh(self):
        return load_project(self.project.root)

    def test_stellar_rms_corners_and_fixed_ground(self):
        project = self.fresh()
        masters = process(project)
        fits = [fit for key, fit in masters.report['registration'].items() if key.startswith('sky:')]
        self.assertEqual(len(fits), 5)
        self.assertLess(max(fit['rms_px'] for fit in fits), .5)
        self.assertTrue(all(fit['corner_matches'] > 0 and fit['corner_rms_px'] < .5 for fit in fits))
        points = np.array([[0, 0, 1], [649, 0, 1], [0, 409, 1], [649, 409, 1], [323, 196, 1.]])
        for fit, true in zip(fits, self.truth['transforms'][1:]):
            error = (points @ (np.asarray(fit['transform']) - np.linalg.inv(true)).T)[:, :2]
            self.assertLess(np.max(np.linalg.norm(error, axis=1)), .35)
        region = ~self.truth['mask']
        safe_ground = (box(region.astype('f4'), 10) > .999) & masters.ground.image.valid
        self.assertGreater(safe_ground.sum(), masters.ground.image.valid.sum()//2)
        rmse = np.sqrt(np.mean((masters.ground.image.rgb[safe_ground] - self.truth['terrain'][safe_ground])**2))
        self.assertLess(rmse, .0024)
        self.assertNotEqual(masters.sky.image.coordinates.space, masters.ground.image.coordinates.space)
        self.assertEqual(render(masters, project.recipe).shape, self.truth['mask'].shape)

    def test_wide_angle_distortion_matches_and_roundtrips(self):
        rng = np.random.default_rng(763)
        shape = (790, 1110)
        lens = Lens(shape, 505, -.08, .015, 'Equidistant')
        sky = rng.uniform([55, 55], [1050, 730], (110, 2))
        angle = np.deg2rad(7.2)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        rotated = lens.pixels(lens.rays(sky) @ rotation.T)
        visible = np.isfinite(rotated).all(axis=1) & (rotated[:, 0] < 1102) & (rotated[:, 0] > 10)
        sky, rotated = sky[visible], rotated[visible]
        def stars(points):
            n = len(points)
            return Stars(points, np.ones(n), np.ones(n), np.ones(n), np.zeros(n, bool), .01, .1)
        fit = sky_fit(stars(sky), stars(rotated), 'in', 'out', lens, lens, rotation=True)
        self.assertGreater(fit.matched, 60)
        self.assertLess(fit.rms, .02)
        self.assertIsNotNone(fit.corner_rms)
        np.testing.assert_allclose(fit.mapping.map(fit.mapping.map(sky), inverse=True), sky, atol=.005)

    def test_anchored_masks_audit_autosave_relink_and_schema(self):
        project = self.fresh()
        draft = Project(project.frames.copy(), Recipe(automatic_mask=False), root=project.root)
        first, second = draft.frames[:2]
        original = load_image(first.source(project.root))
        limits = [int(np.median(np.flatnonzero(~column))) for column in self.truth['mask'].T[:2]]
        stroke = Stroke(first.id, [[320., round(np.mean(limits))]], 10., 'ground')
        draft.strokes.append(stroke)
        draft.recipe.crop = [.1, .1, .9, .9]
        draft.recipe.lens_k1 = -.06
        draft.recipe.ground_reference = second.id
        destination = self.root / 'Project integrity.nightscape'
        draft.save(destination)
        again = load_project(destination)
        self.assertEqual(again.strokes, [stroke])
        self.assertEqual(again.strokes[0].space, Space.DECODED.value)
        selection = make_selection(original, first.id, again.strokes, again.recipe)
        other = make_selection(original, second.id, again.strokes, again.recipe)
        self.assertFalse(selection.sky[stroke.points[0][1], 320])
        self.assertTrue(other.sky[stroke.points[0][1], 320])
        clipped = output_geometry(original, again.recipe, Job())
        self.assertLess(clipped.width, original.width)
        self.assertEqual(again.strokes[0].points, stroke.points)
        renamed = self.root/'Moved input.tif'
        renamed.write_bytes(again.frames[0].source(again.root).read_bytes())
        again.frames[0].relink(renamed)
        again.recipe.adjustments['Global'] = {'exposure': 1.25}
        again.autosave()
        recovered = load_project(destination)
        self.assertTrue(recovered.recovered)
        self.assertEqual(recovered.frames[0].inspect(recovered.root, verify=True), renamed)
        self.assertEqual(recovered.recipe.values('Global')['exposure'], 1.25)
        state = again.state()
        state['schema'] = 999
        atomic_json(destination/'project.json', state)
        before = (destination/'project.json').read_bytes()
        with self.assertRaisesRegex(ProcessingError, 'Unsupported project schema'):
            load_project(destination)
        with self.assertRaisesRegex(ProcessingError, 'Unsupported project schema'):
            again.save()
        self.assertEqual((destination/'project.json').read_bytes(), before)

    def test_png_selection_portability_and_association(self):
        from PIL import Image as Pillow
        project = self.fresh()
        source = project.frames[0]
        image = load_image(source.source(project.root))
        axis = np.linspace(0., 1., image.height, dtype='f4')
        scalar = np.broadcast_to(axis[:, None], image.shape).copy()
        mask = Image(scalar[..., None].repeat(3, axis=2), metadata={'scalar': 'mask'}, domain='stretched')
        png = self.root/'Selection.png'
        export_image(mask, png)
        with Pillow.open(png) as file:
            self.assertEqual(file.mode, 'I;16')
        project.import_sky_mask(source.id, png, image.shape)
        target = self.root/'Mask portability.nightscape'
        project.save(target, portable=True)
        reopened = load_project(target/'Open.nightscape-project')
        data = project_mask(reopened.root, reopened.recipe.imported_masks[source.id], image.shape)
        np.testing.assert_allclose(data, scalar, atol=1./65535)
        reopened.recipe.feather = 0
        selection = make_selection(image, source.id, [], reopened.recipe, imported=data)
        np.testing.assert_allclose(selection.alpha, scalar, atol=1./65535)

    def test_kept_branch_stale_state(self):
        project = self.fresh()
        project.save(self.root/'Pin test.nightscape')
        original = process(project)
        pin_branch(project, original, 'sky')
        project.recipe.method = 'Median'
        report = process(project)
        self.assertEqual(report.report['pins']['sky'], 'kept, stale')
        np.testing.assert_array_equal(report.sky.image.rgb, original.sky.image.rgb)
        self.assertTrue(any('stale' in warning for warning in report.report['warnings']))


class ForegroundAndColor(unittest.TestCase):
    def test_reordered_scope_round_trips_and_validates_terminal_stretch(self):
        from nightscape.engine.edit import EDIT_ORDER
        from nightscape.engine.pipeline import scope_edit
        from nightscape.engine.project import from_state

        pixels = np.broadcast_to(np.asarray([-.1, .32, 2.4], 'f4'), (8, 10, 3)).copy()
        image = Image(pixels)
        recipe = Recipe(adjustments={'Global': {'exposure': 1., 'black': .15}})
        original = scope_edit(image, recipe, 'Global')
        order = list(EDIT_ORDER)
        order[:2] = reversed(order[:2])
        recipe.edit_order['Global'] = order
        reopened = from_state(Project(recipe=recipe).state())
        modified = scope_edit(image, reopened.recipe, 'Global')
        np.testing.assert_allclose(original.rgb, (2. * pixels - .15)/.85, atol=1e-6)
        np.testing.assert_allclose(modified.rgb, 2.*(pixels - .15)/.85, atol=1e-6)
        self.assertEqual(reopened.recipe.edit_order['Global'], order)
        reopened.recipe.edit_order['Global'] = ['stretch', *order[:-1]]
        with self.assertRaisesRegex(ProcessingError, 'stretch must follow'):
            from_state(reopened.state())

    def test_midtone_transfer_has_signed_tails_and_tone_protection(self):
        from nightscape.engine.pipeline import scope_edit

        ramp = np.repeat(np.array([-.2, .03, .3, 1., 2.], 'f4')[None, :, None], 3, axis=2)
        image = Image(ramp)
        stretched = scope_edit(image, Recipe(adjustments={'Sky': {'mtf': .3}}), 'Sky')
        self.assertEqual(stretched.domain, 'stretched')
        self.assertAlmostEqual(float(stretched.rgb[0, 2, 0]), .5, places=6)
        self.assertLess(stretched.rgb[0, 0, 0], 0)
        self.assertGreater(stretched.rgb[0, 4, 0], 1)
        protected = scope_edit(image, Recipe(adjustments={'Global': {'exposure': 1., 'protect_shadows': 1.,
                                                                    'protect_highlights': 1.}}), 'Global')
        np.testing.assert_array_equal(protected.rgb[0, [0, 3, 4]], ramp[0, [0, 3, 4]])
        self.assertAlmostEqual(float(protected.rgb[0, 2, 0]), .6, places=6)

    def test_horizon_match_only_changes_replacement_terrain_near_the_blend(self):
        with tempfile.TemporaryDirectory() as directory:
            height, width = 164, 240
            horizon = 72
            y, x = np.indices((height, width))
            original = (.1 + .02*np.cos(x*.13)*np.cos(y*.2))[..., None] * np.array([1., .87, .85], 'f4')
            ground = original / np.array([1.35, 1.2, 1.1], 'f4')
            mixed = np.where((y < horizon)[..., None], np.array([.035, .05, .06], 'f4'), original)
            render_paths = [Path(directory, 'guide.tif'), Path(directory, 'replacement.tif')]
            for path, rgb in zip(render_paths, (mixed, ground)):
                export_image(Image(rgb), path, bits=32)
            project = Project()
            reference, terrain = project.add(render_paths)
            terrain.role = Role.GROUND
            project.recipe.automatic_mask = False
            project.recipe.feather = 0.
            project.strokes.append(Stroke(terrain.id, [[0, horizon], [width-1, horizon], [width-1, height-1],
                                                        [0, height-1]], 1., 'ground', 'polygon'))
            masters = process(project)
            self.assertIsNotNone(masters.horizon)
            np.testing.assert_allclose(np.exp2(masters.horizon.stops), [1.35, 1.2, 1.1], atol=2e-5)
            original_blend = render(masters, project.recipe)
            project.recipe.horizon_match = 1.
            corrected = render(masters, project.recipe)
            pure_sky = masters.selection.alpha == 1
            np.testing.assert_array_equal(corrected.rgb[pure_sky], original_blend.rgb[pure_sky])
            np.testing.assert_array_equal(corrected.rgb[-20:], original_blend.rgb[-20:])
            self.assertLess(
                np.mean(np.abs(corrected.rgb[horizon+1:horizon+4] - original[horizon+1:horizon+4])),
                .6*np.mean(np.abs(original_blend.rgb[horizon+1:horizon+4] - original[horizon+1:horizon+4])))
            np.testing.assert_array_equal(render(masters, project.recipe, 'foreground').rgb, masters.ground.image.rgb)

    def test_focus_recovers_regions_and_respects_override(self):
        rng = np.random.default_rng(471)
        shape = (128, 156)
        y, x = np.indices(shape)
        detail = .18 + .045 * np.sin(x*.85) * np.sin(y*1.38) + .025*np.sin(x*.21+y*.16)
        sharp = np.repeat(detail[..., None], 3, axis=2).astype('f4')
        soft = box(sharp, 4)
        split = x < 79
        rgb1 = np.where(split[..., None], sharp, soft)
        rgb2 = np.where(split[..., None], soft, sharp)
        rgb2[87:110, 111:135] += .22
        a = Image(rgb1 + rng.normal(0, .001, rgb1.shape).astype('f4'), sources=('near',))
        b = Image(rgb2 + rng.normal(0, .001, rgb2.shape).astype('f4'), sources=('far',))
        stroke = Stroke('ground', [[53, 56]], 7, 'focus', source='far')
        result = focus_fuse([a, b], Coordinates(Space.GROUND, 'ground'), [stroke], ['near', 'far'], 0, Job())
        self.assertEqual(result.source_map[56, 53], 1)
        self.assertGreater(np.mean(result.source_map[18:44, 12:61] == 0), .85)
        self.assertGreater(np.mean(result.source_map[18:44, 91:139] == 1), .85)
        self.assertTrue(result.motion[99, 122])
        np.testing.assert_array_equal(result.image.rgb[99, 122], a.rgb[99, 122])

    def test_known_hdr_radiance_and_motion(self):
        h, w = 54, 62
        y, x = np.mgrid[:h, :w]
        truth = np.repeat((.017 + 1.20*x/w)[..., None], 3, axis=2).astype('f4')
        exposures = np.asarray([1., .23, 2.2], 'f4')
        values = np.minimum(1., exposures[:, None, None, None]*truth)
        values[2, 22:36, 13:24] = .95
        validity = np.ones(values.shape[:3], bool)
        result = hdr_merge(values, validity, exposures, Coordinates(Space.GROUND, 'g'), ('a', 'b', 'c'), [], 0)
        np.testing.assert_allclose(result.image.rgb[4], truth[4], atol=2.e-7)
        self.assertTrue(result.motion[28, 18])
        self.assertGreater(result.image.rgb[4, -1, 0], 1.1)
        fusion = hdr_merge(values, validity, exposures, Coordinates(Space.GROUND, 'g'), ('a', 'b', 'c'), [], 0, True)
        self.assertEqual(fusion.image.domain, 'stretched')

    def test_calibration_never_subtracts_double_bias(self):
        shape = (24, 22, 3)
        def constant(value):
            return Image(np.full(shape, value, 'f4'))
        config = {'iso': 1600, 'exposure': 12}
        frame = Frame('light', '/unused', {}, metadata=config)
        master = Frame('dark', '/unused', {}, Role.DARK, metadata=config)
        bias = Frame('bias', '/unused', {}, Role.BIAS, metadata={'iso': 1600})
        flat = Frame('flat', '/unused', {}, Role.FLAT, metadata={'iso': 1600, 'flat_calibrated': True})
        calibrated = calibrate(constant(.45), frame, [(constant(.12), master), (constant(.03), bias), (constant(.22), flat)], {})
        np.testing.assert_allclose(calibrated.rgb, .33, atol=2.e-7)
        master.metadata = config | {'dark_contains_bias': False}
        calibrated = calibrate(constant(.45), frame, [(constant(.09), master), (constant(.03), bias)], {})
        np.testing.assert_allclose(calibrated.rgb, .33, atol=2.e-7)

    def test_known_photometric_gains_and_coordinate_reference(self):
        points = np.asarray([(x + .31, y + .43) for x in range(34, 410, 48) for y in range(32, 285, 43)])
        gains = [1.29, 1., .77]
        shape = (320, 430)
        image, colors = synthetic_stars(shape, points, gains)
        image.rgb[31:36, 32:37] = 1.2
        solution = Solution.parse(fixture_wcs(shape, sip=True), shape)
        positions = solution.pixel_to_world(points)
        np.testing.assert_allclose(solution.world_to_pixel(positions), points, atol=1.e-5)
        colors[12] *= np.asarray([1.7, 1, .55])
        catalog = Catalog('Synthetic exact response', 'fixture', positions, colors, np.zeros_like(points),
                          np.full(len(points), 2024.), 'synthetic')
        result = calibrate_photometry(image, solution, catalog, 'fixture')
        np.testing.assert_allclose(result.gains, gains, atol=.012, rtol=0)
        self.assertGreater(result.accepted, 30)
        self.assertLess(result.accepted, len(points))
        self.assertEqual(result.confidence, 'supported')
        with self.assertRaisesRegex(ProcessingError, 'unstretched'):
            calibrate_photometry(replace(image, domain='stretched'), solution, catalog, 'fixture')
        with self.assertRaisesRegex(ProcessingError, 'clean catalog matches'):
            calibrate_photometry(Image(np.zeros((*shape, 3), 'f4')), solution, catalog, 'fixture')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sources.xyls'
            write_xyls(path, detect_stars(image))
            self.assertIn(b'SOURCES', path.read_bytes())

    def test_local_catalog_solves_a_wide_rectilinear_field(self):
        rng = np.random.default_rng(6512)
        shape, fov = (460, 640), 72.
        lens = Lens(shape, (shape[1]-1)/2/np.tan(np.deg2rad(fov/2)))
        candidates = rng.uniform([20, 20], [shape[1]-24, shape[0]-24], (73, 2))
        points = []
        for point in candidates:
            if all(np.linalg.norm(point-previous) > 15 for previous in points):
                points.append(point)
        points = np.asarray(points)
        image, colors = synthetic_stars(shape, points)
        ra_dec = np.array([351., 36.])
        east, north, front = sky_basis(ra_dec)
        basis = np.column_stack((-east, -north, front))
        angle = np.deg2rad(17.4)
        roll = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
        stars = angles(lens.rays(points) @ (basis @ roll).T)
        catalog = Catalog('Synthetic wide field', 'fixture', stars, colors, np.zeros_like(stars),
                          np.full(len(stars), 2024.), 'synthetic')
        solution, measured = solve_local_catalog(image, catalog, (349., 35.), fov)
        self.assertGreater(measured['matches'], 45)
        self.assertLess(measured['rms_px'], .35)
        np.testing.assert_allclose(solution.world_to_pixel(stars), points, atol=.25)
        with self.assertRaisesRegex(ProcessingError, 'few stars'):
            solve_local_catalog(image, catalog, (130., -36.), fov)

    def test_curves_glow_and_narrowband_identity(self):
        data = np.linspace(-.08, 1.3, 2000, dtype='f4')
        np.testing.assert_allclose(srgb_decode(srgb_encode(data)), data, atol=5.e-7)
        result = curve(data, [(0, 0), (.38, .54), (1, 1)])
        self.assertTrue((np.diff(result) >= 0).all())
        pts = np.array([(x, y) for x in (30.2, 55.3, 81.1, 109.) for y in (26.5, 52.7, 77.6)])
        image, _ = synthetic_stars((105, 141), pts)
        recipe = Recipe()
        baseline, _, _ = astronomical(image, recipe.values('Sky'), recipe, recipe.values('Stars'), None, Job())
        np.testing.assert_array_equal(baseline.rgb, image.rgb)
        mask, signal = star_signal(image)
        self.assertGreater(signal.max(), .02)
        recipe.adjustments['Stars'] = {'glow': .7, 'glow_threshold': .08}
        softened, _, _ = astronomical(image, recipe.values('Sky'), recipe, recipe.values('Stars'), None, Job())
        self.assertGreater(np.sum(softened.rgb-image.rgb), .1)
        self.assertGreaterEqual(softened.rgb.min(), image.rgb.min())
        recipe.adjustments['Stars']['glow_redistribution'] = 1.
        redistributed, _, _ = astronomical(image, recipe.values('Sky'), recipe, recipe.values('Stars'), None, Job())
        totals = np.sum(redistributed.rgb-image.rgb, axis=(0, 1), dtype='f8')
        np.testing.assert_allclose(totals, 0., atol=3.e-5)
        narrow = .45 * (image.rgb[..., 0] + image.rgb[..., 1])
        narrow[90:95, 94:110] += .09
        ha = Image(np.repeat(narrow[..., None], 3, axis=2))
        measured = measure_ha(image, ha, Job())
        self.assertAlmostEqual(measured.report['continuum_scale'], .9, delta=.01)
        self.assertAlmostEqual(float(np.median(measured.residual[90:95, 94:110])), .09, delta=.011)
        exposure = Recipe(adjustments={'Global': {'exposure': 1., 'temperature': .5}})
        multiplied = tonal(image, exposure.values('Global'))
        np.testing.assert_allclose(multiplied.rgb, image.rgb*np.exp2([1.5, 1., .5]), atol=2.e-7)

    def test_local_brush_coordinate_check_and_individual_levels(self):
        shape = (80, 95)
        image = Image(np.full((*shape, 3), .25, 'f4'), coordinates=Coordinates(Space.SKY, 'anchor'))
        settings = [{'kind': 'Brush', 'points': [[31., 41.]], 'values': [12.], 'anchor': 'anchor',
                     'space': 'sky-reference', 'combine': 'Add'}]
        mask = local_mask(image, settings)
        controls = Recipe().values('Sky')
        adjusted = tonal(image, controls, selection=mask, channel_levels=[[0., 1., .5], [0., 1., 1.], [0., 1., 2.]])
        np.testing.assert_allclose(adjusted.rgb[41, 31], [.5, .25, .125], atol=1.e-7)
        np.testing.assert_array_equal(adjusted.rgb[4, 4], image.rgb[4, 4])
        with self.assertRaisesRegex(ProcessingError, 'different reference canvas'):
            local_mask(replace(image, coordinates=Coordinates(Space.GROUND, 'anchor')), settings)

    def test_mosaic_overlap_balance_and_connectivity(self):
        image, _ = synthetic_stars((108, 146), np.array([[45.2, 52.1], [83., 28.], [117., 67.]]))
        a, b = image.valid.copy(), image.valid.copy()
        a[:, 105:], b[:, :34] = False, False
        outputs, coverage, info = blend_panels([replace(image, valid=a), replace(image, valid=b, rgb=image.rgb*.8)],
                                               Space.SKY, Job())
        self.assertTrue(outputs.valid.all())
        self.assertEqual(int(coverage.max()), 2)
        self.assertAlmostEqual(info['gains'][1][0], 1.25, delta=.008)
        self.assertLess(float(np.max(np.abs(outputs.rgb-image.rgb))), .003)
        points = [(0, 1, .2, 1.3, 14., 5.), (1, 2, 2., 4., 7., 5.)]
        text = [point_line(point) for point in points]
        self.assertEqual(control_points(text), points)
        connected(points, 3, 'sky')
        with self.assertRaisesRegex(ProcessingError, 'disconnected'):
            connected(points[:1], 3, 'sky')


if __name__ == '__main__':
    unittest.main()
