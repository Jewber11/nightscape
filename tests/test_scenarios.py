"""Full project workflows for focus, HDR, measured Ha, and panel preparation."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fixtures.scenarios import emission, foreground, pano, red_nebula, source
from nightscape.engine.core import Coordinates, Image, Job, ProcessingError, Space
from nightscape.engine.edit import astronomical, crop_rectangle, ha_signal_view, red_nebula_view, tonal
from nightscape.engine.geometry import Lens, detect_stars, sky_fit
from nightscape.engine.ha import HaMeasurement, measure_ha
from nightscape.engine.io import load_image
from nightscape.engine.lens_profiles import calibrate_lens, focal_for_field
from nightscape.engine.masks import automatic_sky
from nightscape.engine.mosaic import (CAMERA_TO_PTO, Mosaic, Panel, blend_panels, crop_mosaic, panel_prep, panorama_seam_review,
                                     pto_matrix, pto_poses, reconcile_sky_pose, reference_sky_rotation,
                                     stellar_control_pairs, wcs_overlap)
from nightscape.engine.numerics import box, sample
from nightscape.engine.panorama_time import capture_timestamp
from nightscape.engine.photometry import Solution, angles, sky_basis, solution_cards
from nightscape.engine.pipeline import process, render
from nightscape.engine.project import Mode, Project, Recipe, Role, load_project
from nightscape.engine.red_nebula import estimate_red_nebula


class PanoramaTiming(unittest.TestCase):
    def test_reference_time_matches_equatorial_motion_and_checks_calibration(self):
        lens = Lens((180, 240), 210.)
        image = Image(np.full((*lens.shape, 3), .03, 'f4'), metadata={'timezone': '-05:00'})
        cards = solution_cards((5., 0.), lens.center, -np.eye(2)*np.rad2deg(1/lens.focal))
        panel = Panel('Anchor', image, image, np.ones(lens.shape, 'f4'), lens.focal, '2000:01:01 07:00:00',
                      wcs=Solution.parse(cards))
        self.assertEqual(capture_timestamp(panel.time, '-05:00').isoformat(), '2000-01-01T12:00:00+00:00')
        self.assertIsNone(capture_timestamp(panel.time))
        self.assertIsNone(capture_timestamp('2000-01-01', '-05:00'))
        rotation, receipt = reference_sky_rotation(panel, '2000-01-01T14:00:00+01:00')
        ray = lens.rays(lens.center)
        shift = lens.pixels(rotation @ ray) - lens.center
        self.assertAlmostEqual(shift[0], lens.focal*np.tan(np.deg2rad(15.04106864)), delta=.00003)
        self.assertAlmostEqual(shift[1], 0., delta=.00003)
        self.assertEqual(receipt['seconds_from_anchor'], 3600.)
        self.assertLess(receipt['wcs_lens_rms_px'], 1.e-9)
        original, _ = reference_sky_rotation(replace(panel, wcs=None), '2000-01-01T12:00:00Z')
        np.testing.assert_array_equal(original, np.eye(3))
        with self.assertRaisesRegex(ProcessingError, 'calibrated WCS'):
            reference_sky_rotation(replace(panel, wcs=None), '2000-01-01T13:00:00Z')
        with self.assertRaisesRegex(ProcessingError, 'reference sky frame'):
            reference_sky_rotation(replace(panel, time=None), '2000-01-01T13:00:00Z')
        with self.assertRaisesRegex(ProcessingError, 'lens disagree'):
            reference_sky_rotation(replace(panel, focal=185.), '2000-01-01T13:00:00Z')
        _, fallback = reference_sky_rotation(replace(panel, time=None, wcs=None), None)
        self.assertEqual(fallback['confidence'], 'image anchor')

    def test_shared_canvas_reconciles_different_poses_and_preserves_relative_alignment(self):
        sky = [
            'p f0 w120 h90 v75',
            'i w120 h90 f0 v64 r8 p17 y-6 Eev0.3 TrX0 n"sky-000.tif"',
            'i w120 h90 f0 v=0 r=0 p-42 y18 Eev1 TrX=0 n"sky-001.tif"',
            'c n0 N1 x50 y30 X49 Y32 t0',
        ]
        ground = ['p f0 w120 h90 v75', 'i w120 h90 f0 v64 r0 y0 p90 n"ground-000.tif"']
        ground_pose, _ = next(pto_poses(ground))
        original = [pose for pose, _ in pto_poses(sky)]
        # First reconcile to the terrestrial anchor at the photographed moment.
        aligned = reconcile_sky_pose(sky, ground, np.eye(3))
        aligned_pose = [pose for pose, _ in pto_poses(aligned)]
        np.testing.assert_allclose(aligned_pose[0], ground_pose, atol=1.e-10)
        np.testing.assert_allclose(aligned_pose[0].T @ aligned_pose[1], original[0].T @ original[1], atol=1.e-10)
        np.testing.assert_allclose(original[1], pto_matrix(18, -42, 8), atol=1.e-10)
        self.assertIn('v=0', aligned[2])
        self.assertIn('Eev1', aligned[2])
        self.assertEqual(aligned[-1], sky[-1])

        shift = pto_matrix(9, 5, -7)
        rotated = reconcile_sky_pose(sky, ground, shift)
        sky_pose = [pose for pose, _ in pto_poses(rotated)]
        star_ray = np.array((.12, -.2, 1.))
        np.testing.assert_allclose(sky_pose[0] @ CAMERA_TO_PTO @ star_ray,
                                   ground_pose @ CAMERA_TO_PTO @ shift @ star_ray, atol=1.e-10)
        np.testing.assert_allclose(sky_pose[0].T @ sky_pose[1], original[0].T @ original[1], atol=1.e-10)
        translated = [line.replace('TrX0', 'TrX1') for line in sky]
        with self.assertRaisesRegex(ProcessingError, 'rotation-only'):
            reconcile_sky_pose(translated, ground, shift)
        cyclic = [line.replace('y-6', 'y=0') for line in sky]
        with self.assertRaisesRegex(ProcessingError, 'pose link'):
            reconcile_sky_pose(cyclic, ground, shift)

    def test_crop_keeps_panorama_layers_and_validity_at_the_same_pixels(self):
        values = np.repeat(np.arange(40, dtype='f4').reshape(5, 8, 1)/40, 3, axis=-1)
        image = Image(values.copy())
        image.valid[:, 0] = False
        sky, ground = Image(values*.7), Image(values*.4)
        alpha = values[..., 0]
        coverage = np.arange(40).reshape(image.shape).astype('u2')
        mosaic = Mosaic(image, sky, ground, alpha, coverage, coverage+1, Path('.'), {'canvas_uncovered_pixels': 5})
        bounds = crop_rectangle(image.shape, (.25, .2, .875, .8))
        cropped = crop_mosaic(mosaic, bounds)
        self.assertEqual(cropped.image.shape, (3, 5))
        self.assertEqual(cropped.report['crop_pixels'], [2, 1, 7, 4])
        self.assertEqual(cropped.report['uncovered_pixels'], 0)
        self.assertEqual(cropped.report['canvas_uncovered_pixels'], 5)
        for key in ('image', 'sky', 'ground'):
            np.testing.assert_array_equal(getattr(cropped, key).rgb, getattr(mosaic, key).rgb[1:4, 2:7])
        for key in ('alpha', 'sky_coverage', 'ground_coverage'):
            np.testing.assert_array_equal(getattr(cropped, key), getattr(mosaic, key)[1:4, 2:7])
        with self.assertRaisesRegex(ProcessingError, 'crop is empty'):
            crop_rectangle(image.shape, (0., 0., .02, .1))


class PanoramaBalance(unittest.TestCase):
    def test_matching_a_shared_sky_preserves_structure_and_reports_local_disagreement(self):
        y, x = np.mgrid[-1:1:240j, -1:1:382j]
        sky = .145 + .020*np.sin(13*x+3*y) + .019*np.cos(17*y-2*x) + .025*np.exp(-((y-.22*x)/.21)**2)
        star = .31*np.exp(-((x-.18)**2+(y+.24)**2)/.00018)
        truth = np.stack((sky*1.14+star, sky+star, sky*.87+star*.84), axis=-1).astype('f4')
        gains = np.array([[1., 1., 1.], [.88, .96, 1.05], [1.08, .94, 1.03]])
        planes = np.array([np.zeros((3, 3)),
                           [[.009, -.008, .004], [.026, .018, -.014], [-.018, .012, .023]],
                           [[-.013, .009, .003], [.015, -.027, .017], [.018, .019, -.024]]])
        masks = [x < .27, (x > -.35) & (y < .55), (x > -.35) & (y > -.48)]
        images = []
        for valid, gain, plane in zip(masks, gains, planes):
            difference = plane[0] + x[..., None]*plane[1] + y[..., None]*plane[2]
            images.append(Image(np.asarray((truth+difference)*gain, 'f4'), valid))
        images[1].rgb[80:98, 175:200] += .11
        before, original_coverage, gains_only = blend_panels(images, Space.SKY, Job(), match_sky_gradients=False)
        with tempfile.TemporaryDirectory() as folder:
            after, coverage, matched = blend_panels(images, Space.SKY, Job(), directory=Path(folder))
            np.testing.assert_array_equal(coverage, original_coverage)
            np.testing.assert_array_equal(after.valid, before.valid)
            np.testing.assert_allclose(matched['gains'], 1/gains, atol=.002)
            np.testing.assert_allclose(matched['gradient_planes'], -planes, atol=.0003)
            self.assertEqual(sum(link['model'] == 'gain and sky gradient' for link in matched['overlap']), 2)
            self.assertGreater(float(np.quantile(np.abs(before.rgb - truth), .95)), .015)
            self.assertLess(float(np.quantile(np.abs(after.rgb - truth), .95)), .00025)
            np.testing.assert_allclose(after.rgb[star > .15], truth[star > .15], atol=.0007)
            alpha = np.ones(x.shape, 'f4')
            _, old_review = panorama_seam_review(images, [], [], before, alpha, {'sky': gains_only, 'ground': {}}, Job())
            diagnostic, review = panorama_seam_review(images, [], [], after, alpha, {'sky': matched, 'ground': {}}, Job())
            self.assertGreater(old_review['sky']['p95_disagreement'], .20)
            self.assertLess(review['sky']['p95_disagreement'], .004)
            self.assertEqual(review['sky']['samples_over_25_percent'], 18*25)
            self.assertGreater(diagnostic.rgb[89, 182, 2], .3)

    def test_narrow_overlap_and_foreground_stay_with_gain_matching(self):
        y, x = np.mgrid[-1:1:240j, -1:1:382j]
        texture = np.repeat((.16+.018*np.sin(x*22+y*41))[..., None], 3, axis=2).astype('f4')
        first = Image(texture, x < .08)
        second = Image((texture*.85 + .024*y[..., None]).astype('f4'), x > -.08)
        _, _, narrow = blend_panels([first, second], Space.SKY, Job())
        self.assertEqual(len(narrow['overlap']), 1)
        self.assertEqual(narrow['overlap'][0]['model'], 'gain')
        for space, panels in [(Space.SKY, [first, second]),
                              (Space.GROUND, [replace(first, valid=x < .5), replace(second, valid=x > -.5)])]:
            result, _, balance = blend_panels(panels, space, Job())
            baseline, _, _ = blend_panels(panels, space, Job(), match_sky_gradients=False)
            np.testing.assert_array_equal(balance['gradient_planes'], np.zeros((2, 3, 3)))
            np.testing.assert_array_equal(result.rgb, baseline.rgb)


class NarrowbandMeasurement(unittest.TestCase):
    def test_psf_matched_continuum_recovers_signed_signal_and_protects_stellar_cores(self):
        y, x = np.mgrid[:220, :272]
        background = .036 + .00007*x + .000035*y
        continuum, line = background.copy(), background*.73 + .0024
        for i, (sx, sy) in enumerate((xx, yy) for xx in range(27, 260, 34) for yy in range(26, 210, 34)):
            squared = (x-sx-.31)**2 + (y-sy-.19)**2
            flux = .86 + .23*(i%5)
            continuum += flux/(2*np.pi*.92**2) * np.exp(-squared/(2*.92**2))
            line_flux = flux*.73 * (2.3 if i in (3, 19) else 1)
            line += line_flux/(2*np.pi*1.64**2) * np.exp(-squared/(2*1.64**2))
        positive = np.exp(-((x-142)/11)**2-((y-113)/10)**2)*.051
        negative = np.exp(-((x-45)/9)**2-((y-44)/8)**2)*.018
        line += positive - negative
        broadband = Image(np.asarray(continuum[..., None]*[1.1, .9, .78], 'f4'), (y < 183) | (x > 210),
                          Coordinates(Space.SKY, 'anchor'))
        narrowband = Image(np.repeat(line[..., None], 3, axis=2).astype('f4'))
        measured = measure_ha(broadband, narrowband, Job())
        info = measured.report
        self.assertEqual(info['broadened'], 'broadband continuum')
        self.assertAlmostEqual(info['broadband_width_px'], .92, delta=.025)
        self.assertAlmostEqual(info['ha_width_px'], 1.64, delta=.025)
        self.assertAlmostEqual(info['continuum_scale'], .73, delta=.002)
        self.assertGreaterEqual(info['measured_apertures'] - info['continuum_stars'], 2)
        sky = measured.valid & (measured.protection < .1)
        self.assertLess(np.quantile(np.abs(measured.residual[sky] - (positive-negative)[sky]), .95), .0001)
        self.assertFalse(measured.valid[183, 100])
        self.assertEqual(measured.residual[183, 100], 0)
        self.assertGreater(measured.residual[113, 142], .050)
        self.assertLess(measured.residual[44, 45], -.017)
        recipe = Recipe(adjustments={'Sky': {'ha_amount': .8}})
        values = recipe.values('Sky')
        preview = ha_signal_view(broadband, narrowband, values, Job(), measurement=measured)
        self.assertGreater(preview.rgb[113, 142, 0], .15)
        self.assertGreater(preview.rgb[44, 45, 2], .05)
        result, _, _ = astronomical(broadband, values, recipe, recipe.values('Stars'), narrowband, Job(),
                                    measurement=measured)
        self.assertGreater(result.rgb[113, 142, 0] - broadband.rgb[113, 142, 0], .03)
        np.testing.assert_array_equal(result.rgb[44, 45], broadband.rgb[44, 45])
        np.testing.assert_array_equal(result.rgb[measured.protection == 1], broadband.rgb[measured.protection == 1])
        np.testing.assert_array_equal(result.valid, broadband.valid)
        recipe.local_masks = {'Sky': [{'anchor': 'anchor', 'space': Space.SKY, 'kind': 'Brush', 'values': [12.],
                                       'points': [[142., 113.]], 'combine': 'Subtract'}]}
        corrected, _, _ = astronomical(broadband, values, recipe, recipe.values('Stars'), narrowband, Job(),
                                       measurement=measured)
        np.testing.assert_array_equal(corrected.rgb[113, 142], broadband.rgb[113, 142])
        self.assertGreater(corrected.rgb[113, 157, 0] - broadband.rgb[113, 157, 0], .003)
        reverse_broad = Image(np.repeat(((line-positive+negative)/.73)[..., None], 3, axis=2).astype('f4'))
        reverse_line = Image(np.repeat((continuum*.73 + positive-negative)[..., None], 3, axis=2).astype('f4'))
        reverse = measure_ha(reverse_broad, reverse_line, Job())
        self.assertEqual(reverse.report['broadened'], 'narrowband')
        self.assertAlmostEqual(reverse.report['continuum_scale'], .73, delta=.002)
        self.assertGreater(reverse.residual[113, 142], .048)


class BroadbandRed(unittest.TestCase):
    def test_diffuse_red_fit_mask_and_mix_on_the_registered_sky(self):
        with tempfile.TemporaryDirectory() as directory:
            root = red_nebula(Path(directory))
            project = load_project(root)
            masters = process(project)
            truth = np.load(Path(directory)/'red-nebula-truth.npz')
            sky = masters.sky.image
            automatic = render(masters, project.recipe, 'red-emission')
            metadata = automatic.metadata['red_nebula']
            self.assertEqual(metadata['model'], 'RGB')
            np.testing.assert_allclose(metadata['coefficients'], truth['continuum'][:2], atol=.018)
            self.assertAlmostEqual(metadata['intercept'], .007, delta=.002)
            self.assertAlmostEqual(metadata['noise_sigma'], .002, delta=.0005)
            self.assertGreater(automatic.rgb[104, 132, 0], .19)
            quiet = truth['sky'] & (truth['diffuse'] < .002)
            self.assertEqual(np.count_nonzero(automatic.rgb[quiet]), 0)
            self.assertEqual(float(automatic.rgb[105, 138, 0]), 0.)
            self.assertEqual(np.count_nonzero(automatic.rgb[~truth['sky']]), 0)
            project.recipe.red_samples[sky.coordinates.anchor] = truth['points'].tolist()
            project.recipe.color_gains = [1.08, .97, 1.1]
            neutral = replace(project.recipe, adjustments={})
            base = render(masters, neutral, 'sky')
            edited = render(masters, project.recipe, 'sky')
            preview = render(masters, project.recipe, 'red-emission')
            fit = preview.metadata['red_nebula']
            self.assertTrue(fit['reviewed'])
            np.testing.assert_allclose(fit['coefficients'], [1.08*.81/.97, 1.08*.41/1.1], atol=.025)
            self.assertEqual(fit, edited.metadata['red_nebula'])
            strength = preview.rgb[..., 0] * .8 / 4
            expected = strength / (1 + np.maximum(base.rgb[..., 0], 0) + strength)
            np.testing.assert_allclose(edited.rgb[..., 0] - base.rgb[..., 0], expected, atol=2.e-7)
            np.testing.assert_array_equal(edited.rgb[..., 1:], base.rgb[..., 1:])
            np.testing.assert_array_equal(edited.rgb[105, 138], base.rgb[105, 138])
            composite = render(masters, project.recipe)
            original = render(masters, neutral)
            ground = masters.selection.alpha == 0
            np.testing.assert_array_equal(composite.rgb[ground], original.rgb[ground])
            project.recipe.local_masks['Sky'] = [{'anchor': sky.coordinates.anchor, 'space': Space.SKY,
                                                  'kind': 'Brush', 'values': [14.], 'points': [[132., 104.]],
                                                  'combine': 'Subtract'}]
            masked = render(masters, project.recipe, 'red-emission')
            self.assertEqual(float(masked.rgb[104, 132, 0]), 0.)
            self.assertGreater(float(masked.rgb[104, 154, 0]), .08)
            truth.close()

    def test_rank_deficient_continuum_and_ha_only_signal_stay_separate(self):
        y, x = np.mgrid[:115, :145]
        gray = (.044+.055*x/145+.009*np.cos(y/8)).astype('f4')
        rgb = np.repeat(gray[..., None], 3, axis=2)
        sky = Image(rgb)
        recipe = Recipe(adjustments={'Sky': {'ha_amount': .7, 'red_emission': 1.}})
        signal = (.09*np.exp(-((x-90)/16)**2-((y-50)/12)**2)).astype('f4')
        protect = np.zeros(sky.shape, 'f4')
        measured = HaMeasurement(signal, protect, protect, sky.valid, {'continuum_scale': .8})
        mask, report = estimate_red_nebula(sky, recipe.values('Sky'), (), Job())
        self.assertEqual(report['model'], 'shared green-blue')
        self.assertFalse(mask.any())
        rgb_and_ha, _, _ = astronomical(sky, recipe.values('Sky'), recipe, recipe.values('Stars'), sky, Job(),
                                        measurement=measured)
        ha_only = replace(recipe, adjustments={'Sky': {'ha_amount': .7}})
        only, _, _ = astronomical(sky, ha_only.values('Sky'), ha_only, ha_only.values('Stars'), sky, Job(),
                                  measurement=measured)
        self.assertGreater(rgb_and_ha.rgb[50, 90, 0] - sky.rgb[50, 90, 0], .05)
        np.testing.assert_array_equal(rgb_and_ha.rgb, only.rgb)

    def test_broad_red_sunset_is_attenuated_with_a_local_override_available(self):
        photograph = load_image(Path('fixtures/real/evening-glow.jpg'))
        image = Image(photograph.rgb[::3, ::3], coordinates=Coordinates(Space.SKY, 'evening-glow'),
                      domain=photograph.domain)
        image.valid &= automatic_sky(image, Job())[0]
        recipe = Recipe()
        preview = red_nebula_view(image, recipe, Job())
        report = preview.metadata['red_nebula']
        self.assertGreater(report['candidate_sky_fraction'], .45)
        self.assertLess(report['automatic_strength'], .07)
        self.assertLess(preview.rgb.max(), .20)
        y, x = np.unravel_index(np.argmax(preview.rgb[..., 0]), image.shape)
        recipe.local_masks['Sky'] = [{'anchor': 'evening-glow', 'space': Space.SKY, 'kind': 'Brush',
                                      'values': [22.], 'points': [[x, y]], 'combine': 'Replace'}]
        local = red_nebula_view(image, recipe, Job())
        self.assertEqual(local.metadata['red_nebula']['automatic_strength'], 1.)
        self.assertGreater(local.rgb[y, x, 0], preview.rgb[y, x, 0]*10)


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        foreground(cls.root)
        emission(cls.root)
        folder = cls.root/'panorama'
        folder.mkdir()
        pano(folder, -.022)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def load(self, name):
        return load_project(self.root/(name+'.nightscape'))

    def test_focus_and_hdr_projects(self):
        focus = self.load('Foreground focus')
        masters = process(focus)
        self.assertTrue(masters.ground.image.valid.all())
        self.assertEqual(masters.ground.image.metadata['focus_groups'], ['Near', 'Far'])
        self.assertIsNotNone(masters.motion)
        self.assertGreater(int(masters.motion.sum()), 100)
        hdr = self.load('Foreground HDR')
        hdr_result = process(hdr)
        self.assertEqual(hdr_result.ground.image.domain, 'linear')
        self.assertGreater(float(hdr_result.ground.image.rgb.max()), 1.05)

    def test_measured_hydrogen_preserves_foreground_and_neutral_identity(self):
        project = self.load('Registered Ha simulation')
        masters = process(project)
        neutral = replace(project.recipe, adjustments={})
        base = render(masters, neutral)
        enhanced = render(masters, project.recipe)
        terrain = ~masters.selection.sky & (masters.selection.alpha < .0001) & enhanced.valid
        # Compositing on cached identity coordinates preserves the entire solid-terrain interior.
        np.testing.assert_allclose(enhanced.rgb[terrain], base.rgb[terrain], atol=3.e-7)
        self.assertTrue(masters.ha is not None)
        self.assertGreater(float((enhanced.rgb[..., 0]-base.rgb[..., 0]).max()), .025)
        self.assertTrue(set(masters.ha.sources).issubset(enhanced.sources))
        diagnostic = render(masters, project.recipe, 'ha-signal')
        self.assertGreater(float(diagnostic.rgb.max()), .1)

    def test_neutral_ha_preview_normalizes_exposure_and_checks_filter_identity(self):
        project = self.load('Registered Ha simulation')
        project.recipe.adjustments = {}
        anchor = next(frame for frame in project.frames if frame.role == Role.HA)
        anchor.metadata.update(filter_bandwidth_nm=5., camera_model='Synthetic mono')
        decoded = load_image(anchor.source(project.root))
        with tempfile.TemporaryDirectory() as directory:
            additional = source(project, Path(directory), 'Short narrowband', decoded.rgb * .45, Role.HA,
                                exposure=18., filter=anchor.metadata['filter'], filter_bandwidth_nm=5.)
            masters = process(project)
            self.assertAlmostEqual(masters.report['ha']['sources'][1]['relative_gain'], 1/.45, delta=.008)
            self.assertGreater(masters.report['ha']['sources'][1]['normalization_stars'], 15)
            self.assertEqual(masters.report['ha']['sources'][0]['bandwidth_nm'], 5.)
            preview = render(masters, project.recipe, 'ha-signal')
            recipe = replace(project.recipe, adjustments={'Sky': {'ha_continuum': 1.13}})
            changed = render(masters, recipe, 'ha-signal')
            self.assertGreater(np.max(np.abs(preview.rgb - changed.rgb)), .005)
            self.assertEqual(changed.metadata['continuum_multiplier'], 1.13)
            additional.metadata['filter'] = 'Ha + OIII dual-band'
            neutral = process(project)
            self.assertIsNone(neutral.ha_measurement)
            self.assertTrue(any('single-band Ha' in item for item in neutral.report['warnings']))
            project.recipe.adjustments = {'Sky': {'ha_amount': .5}}
            with self.assertRaisesRegex(ProcessingError, 'single-band Ha'):
                process(project)
            additional.path = str(Path(directory)/'Missing Ha.tif')
            project.recipe.adjustments = {}
            missing = process(project)
            self.assertTrue(missing.sky.image.valid.any())
            self.assertIsNone(missing.ha_measurement)
            self.assertTrue(any('Missing Ha' in item for item in missing.report['warnings']))

    def test_panorama_rectification_and_known_star_overlap(self):
        project = load_project(self.root/'panorama'/'Multirow panorama.nightscape')
        truth = Lens((310, 470), focal_for_field(470, 63., 'Rectilinear'), -.022)
        points = np.random.default_rng(894).uniform((8., 8.), (461., 301.), (146, 2))
        profile = calibrate_lens(truth.shape, np.column_stack((points, angles(truth.rays(points)))),
                                 field=66., projection='Rectilinear', name='Calibrated panorama lens',
                                 metadata={}, digest='synthetic')
        project.recipe.lens_profile = profile.state()
        panels = panel_prep(project, [frame.group for frame in project.frames], Job(), 46.)
        first, second = panels[:2]
        self.assertAlmostEqual(first.profile_field, 63., delta=.01)
        self.assertAlmostEqual(first.decoded_lens.k1, -.022, delta=.001)
        initial, moved = detect_stars(first.sky), detect_stars(second.sky)
        fit = sky_fit(moved, initial, '2', '1', Lens(second.sky.shape, second.focal),
                      Lens(first.sky.shape, first.focal), rotation=True)
        self.assertGreater(fit.matched, 20)
        self.assertLess(fit.rms, .42)
        self.assertTrue(first.time and second.time and first.time != second.time)
        self.assertTrue(first.ground.valid.any() and second.sky.valid.any())
        _, report = stellar_control_pairs(panels[:2], Job())
        self.assertEqual(report[f'{first.name} / {second.name}']['method'], 'matched photographed stars')

    def test_panorama_wcs_recovers_sky_only_overlap_and_flags_optical_disagreement(self):
        east, north, forward = sky_basis((358., 35.))
        camera = np.column_stack((-east, -north, forward))
        c, s = np.cos(.22), np.sin(.22)
        turn = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

        def make_panel(name, shape, orientation):
            lens = Lens(shape, shape[1]*.86)
            center = angles(orientation[:, 2])
            basis = np.array(sky_basis(center)[:2])
            matrix = basis @ orientation[:, :2] * (180 / np.pi / lens.focal)
            cards = solution_cards(center, lens.center, matrix) + (f'IMAGEW  = {shape[1]}',)
            wcs = Solution.parse(cards, shape)
            valid = np.ones(shape, bool)
            valid[int(shape[0]*.64):] = False
            valid[35:56, 75:100] = False
            image = Image(np.full((*shape, 3), .025, 'f4'), valid)
            return Panel(name, image, image, valid.astype('f4'), lens.focal, None, wcs=wcs), lens

        first, lens_a = make_panel('West', (180, 250), camera)
        second, lens_b = make_panel('East', (240, 320), camera @ turn)
        points, targets, rms = wcs_overlap(first, second, lens_a, lens_b)
        self.assertGreater(len(points), 30)
        self.assertLess(rms, 1.e-8)
        np.testing.assert_allclose(lens_b.rays(targets) @ turn.T, lens_a.rays(points), atol=1.e-10)
        self.assertTrue(sample(first.sky.valid, points, nearest=True)[0].all())
        self.assertTrue(sample(second.sky.valid, targets, nearest=True)[0].all())
        controls, report = stellar_control_pairs([first, second], Job())
        self.assertEqual(report['West / East']['method'], 'calibrated celestial WCS')
        self.assertEqual(len(controls), len(points))
        incorrect_lens = replace(lens_b, focal=lens_b.focal*1.18)
        with self.assertRaisesRegex(ProcessingError, 'disagree with the panorama lens geometry'):
            wcs_overlap(first, second, lens_a, incorrect_lens)
        with self.assertRaisesRegex(ProcessingError, 'different image size'):
            Solution.parse(second.wcs.cards, first.sky.shape)

    def test_panorama_review_locates_overlap_and_coverage_disagreements(self):
        shape = (70, 110)
        values = np.full((*shape, 3), .1, 'f4')
        first, second = Image(values.copy()), Image(values.copy())
        second.rgb[9:18, 25:41, 0] = .2
        first.valid[:, 94:] = False
        second.valid[:, :12] = False
        mask = np.ones_like(values)
        mask[35:] = 0
        shifted = mask.copy()
        shifted[35:40, 25:41] = 1
        composite = Image(values, first.valid | second.valid)
        composite.valid[-2:, :5] = False
        gains = {'gains': [[1., 1., 1.], [1., 1., 1.]]}
        visual, review = panorama_seam_review([first, second], [first, second], [Image(mask), Image(shifted)],
                                              composite, mask[..., 0], {'sky': gains, 'ground': gains}, Job())
        np.testing.assert_array_equal(visual.rgb[69, 0], [1., 0., 0.])
        np.testing.assert_array_equal(visual.rgb[37, 35], [0., 1., 0.])
        np.testing.assert_array_equal(visual.rgb[12, 35], [0., 0., .5])
        np.testing.assert_array_equal(visual.rgb[20, 35], [0., 0., 0.])
        self.assertEqual(review['sky']['samples_over_25_percent'], 9*16)
        self.assertEqual(review['ground']['samples_over_25_percent'], 0)
        self.assertEqual(review['horizon']['samples_over_25_percent'], 5*16)

    def test_combined_bracket(self):
        project = Project()
        y, x = np.mgrid[:110, :158]
        pattern = (.24 + .10*np.sin(x*1.3)*np.sin(y*1.2)) * (.25 + 4.8*(x/157)**2)
        sharp = np.repeat(pattern.astype('f4')[..., None], 3, axis=2)
        blurred = box(sharp, 4)
        for exposure in (.38, 1.8):
            for position in ('near', 'far'):
                selected = x < 76 if position == 'near' else x >= 76
                values = np.where(selected[..., None], sharp, blurred)
                frame = source(project, self.root, f'Combined {exposure} {position}', np.minimum(values*exposure, .999),
                               Role.FOCUS, exposure=exposure, iso=1600., aperture=2.8)
                frame.focus = position
        project.recipe = Recipe(mode=Mode.GROUND_ONLY, foreground='Focus + HDR', automatic_mask=False, feather=0.)
        result = process(project)
        self.assertEqual(result.ground.image.metadata['focus_groups'], ['near', 'far'])
        self.assertEqual(len(result.ground.image.sources), 4)
        self.assertGreater(np.mean(result.focus_sources[16:56, 15:58] == 0), .7)
        self.assertGreater(np.mean(result.focus_sources[16:56, 98:141] == 1), .7)
        project.frames[-1].included = False
        with self.assertRaisesRegex(ProcessingError, 'complete matching bracket'):
            process(project)
