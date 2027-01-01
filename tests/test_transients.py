"""Registered trail marks, measurement coverage and pre-stack review."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fixtures.generate import generate
from nightscape.engine.core import Coordinates, Image, Job, Space
from nightscape.engine.geometry import Mapping
from nightscape.engine.integration import Contribution, integrate
from nightscape.engine.io import load_image
from nightscape.engine.pipeline import pinned_signature, process, time_filter
from nightscape.engine.project import Frame, Stroke, load_project
from nightscape.engine.transients import TrailReview, review_positive_residuals


class TrailReviewTests(unittest.TestCase):
    def test_time_window_reads_separate_exif_utc_offsets(self):
        anchor = Frame('anchor', 'anchor.tif', {}, metadata={'capture_time': '2026:08:03 01:00:00', 'timezone': '-04:00'})
        near = Frame('near', 'near.tif', {}, metadata={'capture_time': '2026:08:03 05:01:00', 'timezone': '+00:00'})
        late = Frame('late', 'late.tif', {}, metadata={'capture_time': '2026-08-03T05:20:00Z'})
        unknown = Frame('unknown', 'unknown.tif', {}, metadata={'capture_time': '2026:08:03 01:00:30'})
        frames = [anchor, near, late, unknown]
        images = {item.id: Image(np.zeros((12, 12, 3), 'f4')) for item in frames}
        warnings = []
        self.assertEqual(time_filter(frames, anchor, images, 2., warnings), [anchor, near])
        self.assertEqual(len(warnings), 1)
        self.assertIn('unknown.tif', warnings[0])

    def test_registration_and_coverage_keep_one_observed_sample_in_all_methods(self):
        shape = (160, 345)
        base = np.full((*shape, 3), .04, 'f4')
        sky = np.ones(shape, bool)
        rgb, valid, keep = base.copy(), sky.copy(), np.zeros(shape, bool)
        kept = np.s_[110:115, 313:321]
        discarded = np.s_[28:31, 57:74]
        rgb[kept] = (.68, .55, .32)
        rgb[discarded] = .82
        valid[discarded] = False
        keep[kept] = True
        keep[135:140, 50:60] = True
        valid[135:140, 50:60] = False
        moving = np.eye(3)
        moving[:2, 2] = (5, -3)
        reviewable = Contribution(Image(rgb), Mapping('marked', 'ref', Space.SKY, moving),
                                  valid, weight=.8, retain=keep)
        frames = [Contribution(Image(base), Mapping(str(index), 'ref', Space.SKY), sky) for index in range(5)]
        output = np.s_[107:112, 318:326]
        suppressed = np.s_[25:28, 62:79]
        for method, inputs in [('Mean', frames), ('Median', frames), ('Robust mean', frames),
                               ('Robust mean', frames[:2])]:
            with self.subTest(method=method, count=len(inputs)):
                result = integrate([*inputs, reviewable], shape, Coordinates(Space.SKY, 'ref'),
                                   method, 32, Job(), 'test sky')
                np.testing.assert_array_equal(result.image.rgb[output], rgb[kept])
                np.testing.assert_array_equal(result.coverage[output], 1)
                np.testing.assert_array_equal(result.effective[output], 1.)
                np.testing.assert_array_equal(result.weight[output], np.float32(.8))
                np.testing.assert_array_equal(result.rejected[output], 0)
                np.testing.assert_array_equal(result.image.variance[output], 0.)
                np.testing.assert_allclose(result.image.rgb[suppressed], .04, atol=1.e-7)
                np.testing.assert_array_equal(result.coverage[suppressed], len(inputs))
                np.testing.assert_array_equal(result.coverage[133:136, 56:60], len(inputs))

    def test_review_maps_positive_residuals_to_decoded_sky(self):
        shape = (85, 130)
        data = np.full((*shape, 3), .035, 'f4')
        valid = np.ones(shape, bool)
        frames = [Contribution(Image(data), Mapping(str(n), 'ref', Space.SKY), valid) for n in range(2)]
        baseline = integrate(frames, shape, Coordinates(Space.SKY, 'ref'), 'Mean', 32, Job(), 'test sky')
        data = data.copy()
        data[21:23, 23:87] += .27
        data[72:75, 20:95] += .4
        data[50:55, 27:62] -= .02
        sky = valid.copy()
        sky[65:] = False
        baseline.coverage[24:26, 32:36] = 1
        matrix = np.eye(3)
        matrix[:2, 2] = (3, 3)
        review = TrailReview(Mapping('input', 'ref', Space.SKY, matrix), 1., .002)
        overlay = review_positive_residuals(Image(data), sky, baseline, review, Job())
        self.assertTrue((overlay[21:23, 40:65] > .95).all())
        self.assertFalse(overlay[21:23, 29:33].any())
        self.assertFalse(overlay[49:55].any())
        self.assertFalse(overlay[65:].any())

    def test_saved_trail_brushes_change_only_sky_processing(self):
        with TemporaryDirectory() as temp:
            width, height = 360, 226
            project = generate(Path(temp), width, height, 6)
            project.recipe.method = 'Mean'
            before = process(project)
            edited = project.frames[3]
            anchor = project.recipe.sky_reference
            ground_signature = pinned_signature(project, 'ground', project.recipe.ground_reference)
            baseline_signature = pinned_signature(project, 'sky', anchor, include_trails=False)
            row = height//4
            project.strokes.extend([
                Stroke(edited.id, [[104., row], [145., row]], 3., 'trail-keep'),
                Stroke(edited.id, [[208., row], [249., row]], 4., 'trail-reject'),
                Stroke(edited.id, [[135., row]], 1., 'trail-erase'),
            ])
            project.save(project.root)
            reopened = load_project(project.root)
            after = process(reopened)
            self.assertEqual(ground_signature, after.report['signatures']['ground'])
            self.assertEqual(baseline_signature, after.report['trail_review_signature'])
            self.assertNotEqual(after.report['signatures']['sky'], before.report['signatures']['sky'])
            mapping = after.trail_reviews[edited.id].mapping
            wanted, unwanted, erased = np.rint(mapping.map(np.array([[123., row], [230., row], [135., row]]))).astype(int)
            yx = lambda point: (point[1], point[0])
            self.assertGreater(float(after.sky.image.rgb[yx(wanted)].mean() - before.sky.image.rgb[yx(wanted)].mean()), .12)
            self.assertLess(float(after.sky.image.rgb[yx(unwanted)].mean() - before.sky.image.rgb[yx(unwanted)].mean()), -.015)
            self.assertEqual(after.sky.coverage[yx(wanted)], 1)
            np.testing.assert_array_equal(after.sky.image.rgb[yx(erased)], before.sky.image.rgb[yx(erased)])
            np.testing.assert_array_equal(after.ground.image.rgb, before.ground.image.rgb)
            capture = load_image(edited.source(project.root))
            native = np.array([[123., row]])
            self.assertGreater(float(capture.rgb[row, int(native[0, 0])].mean()), .28)
            reopened.recipe.sky_reference_only = True
            instant = process(reopened)
            self.assertEqual(instant.sky.image.sources, (anchor,))
            self.assertEqual(instant.report['sky_timing']['strategy'], 'reference only')
            self.assertIn(edited.id, instant.report['sky_timing']['excluded_sources'])
            np.testing.assert_array_equal(instant.ground.image.rgb, before.ground.image.rgb)
