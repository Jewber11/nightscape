"""Calibration, reuse, and optical field diagnostics with known camera geometry."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fixtures.scenarios import camera_rotation, optics
from nightscape.engine.core import ProcessingError
from nightscape.engine.geometry import Lens
from nightscape.engine.lens_profiles import calibrate_lens, lens_profile, read_lens_matches, read_lens_profile
from nightscape.engine.mosaic import apply_panel_fields
from nightscape.engine.photometry import angles
from nightscape.engine.pipeline import process
from nightscape.engine.project import atomic_json, load_project


class LensProfiles(unittest.TestCase):
    def test_fisheye_fit_validates_in_the_outer_field_and_survives_orientation_change(self):
        rng = np.random.default_rng(1451)
        truth = Lens((824, 1132), 538., -.052, .014, 'Equidistant')
        points = rng.uniform((20., 20.), (1112., 804.), (165, 2))
        world = truth.rays(points) @ camera_rotation(-35, 22).T
        measured = points + rng.normal(0, .035, points.shape)
        measured[[23, 72, 124]] += [2.7, -1.7]
        measured[:, 0] = 2*truth.center[0] - measured[:, 0]
        matches = np.column_stack((measured, angles(world)))
        optics_metadata = {'camera_model': 'Fixture camera', 'lens': 'Wide field', 'focal_length': 20.}
        profile = calibrate_lens(truth.shape, matches, field=120., projection='Equidistant', name='Wide field',
                                 metadata=optics_metadata, digest='synthetic')
        report = profile.measurement
        self.assertTrue(report['mirror_x'])
        self.assertEqual(report['radial_order'], 2)
        self.assertLess(report['validation_rms_px'], .065)
        self.assertLess(report['corner_rms_px'], .067)
        self.assertGreater(report['uncorrected_validation_rms_px'], 3.)
        self.assertAlmostEqual(profile.k1, truth.k1, delta=.001)
        self.assertAlmostEqual(profile.k2, truth.k2, delta=.001)
        rotated, unknown = profile.for_frame((1132//2, 824//2), optics_metadata)
        self.assertAlmostEqual(rotated.scale, truth.scale*.5, delta=.25)
        self.assertEqual(unknown, [])
        with self.assertRaisesRegex(ProcessingError, '20 mm'):
            profile.for_frame(truth.shape, optics_metadata | {'focal_length': 23.})
        with self.assertRaisesRegex(ProcessingError, 'aspect ratio'):
            profile.for_frame((824, 900), optics_metadata)
        with self.assertRaisesRegex(ProcessingError, 'safely invert'):
            lens_profile(replace(profile, k1=-.25, k2=-.2).state())
        with self.assertRaisesRegex(ProcessingError, 'across all four quadrants'):
            calibrate_lens(truth.shape, matches[(points[:, 0] > 250) & (points[:, 0] < 800)
                                              & (points[:, 1] > 180) & (points[:, 1] < 610)],
                           field=120., projection='Equidistant', name='Center field',
                           metadata=optics_metadata, digest='synthetic')

    def test_portable_profile_improves_registered_corner_stars_and_records_optical_shifts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project_path = optics(root)
            project = load_project(project_path)
            baseline = process(project)
            matches, digest = read_lens_matches(root/'Measured stars.csv')
            calibrated = calibrate_lens((824, 1132), matches, field=77., projection='Rectilinear', name='Measured wide',
                                        metadata=project.frames[0].metadata, digest=digest)
            profile_file = root/'Measured wide.json'
            atomic_json(profile_file, calibrated.state(), overwrite=False)
            project.recipe.lens_profile = read_lens_profile(profile_file).state()
            project.save(project.root)
            saved = load_project(project.root)
            result = process(saved)
            self.assertEqual(saved.recipe.lens_profile, calibrated.state())
            self.assertGreater(next(iter(baseline.report['registration'].values()))['corner_rms_px'], .5)
            self.assertEqual(len(result.sky.image.sources), 3)
            self.assertEqual(len(result.report['registration']), 2)
            for fit in result.report['registration'].values():
                self.assertLess(fit['corner_rms_px'], .13)
                self.assertLess(fit['field_diagnostics']['outer']['rms_px'], .13)
                self.assertGreater(fit['field_diagnostics']['outer']['matches'], 12)
            frame = saved.frames[0].id
            field = result.report['quality'][frame]['stellar_field']
            self.assertGreater(field['outer']['chromatic_stars'], 12)
            self.assertGreater(field['outer']['red_green_centroid_px'], .18)
            self.assertLess(field['center']['red_green_centroid_px'], .06)
            check = result.report['lens_profile']['sky_frames'][frame]
            self.assertAlmostEqual(check['focal_pixels'], 342.5, delta=.25)
            self.assertEqual(check['unverified_metadata'], [])
            saved.frames[1].metadata['lens'] = 'Different lens'
            with self.assertRaisesRegex(ProcessingError, 'expects lens Fixture wide lens'):
                process(saved)

    def test_profile_panel_fields_replace_explicit_values_and_hugin_links(self):
        source = ['p f0 w120 h90 v75', 'i w120 h90 f0 v64 Eev0 n"sky-000.tif"',
                  'i w90 h120 f0 v=0 Eev1 n"sky-001.tif"']
        output = apply_panel_fields(source, [62.4, 47.2])
        self.assertEqual(output[0], source[0])
        self.assertIn('v62.4 Eev0', output[1])
        self.assertIn('v47.2 Eev1', output[2])
        with self.assertRaisesRegex(ProcessingError, 'one image record'):
            apply_panel_fields(source, [1.])
