"""Verify decoded detail, mask coverage and a reviewed real-photo baseline."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from nightscape.engine.core import Image
from nightscape.engine.io import load_image
from nightscape.engine.masks import automatic_sky, guide_seeds, make_selection
from nightscape.engine.project import Recipe, Stroke


class SkySelections(unittest.TestCase):
    def test_decoded_sky_restores_subpixel_proxy_ground_and_openings(self):
        y, _ = np.indices((240, 1024))
        expected = y < 142
        for x in (124, 227, 400, 637, 961):
            expected[131:142, x] = False
        for x in (137, 293, 509, 641, 997):
            expected[143:148, x] = True
        terrain, sky = np.array((.004, .008, .010)), np.array((.023, .030, .057))
        image = Image(terrain + expected[..., None]*(sky-terrain))
        selected, confidence = automatic_sky(image)
        branches = (y < 142) & ~expected
        holes = (y >= 142) & expected
        self.assertIn('automatic skyline estimate', confidence)
        self.assertGreater(np.mean(~selected[branches]), .85)
        self.assertGreater(np.mean(selected[holes]), .9)
        self.assertGreater(np.mean(selected == expected), .999)

    def test_edge_alpha_recovers_linear_opacity_across_tiles(self):
        y, _ = np.indices((215, 750))
        opacity = (y < 145).astype('f4')
        opacity[143:147] = np.array([.8, .57, .27, .12])[:, None]
        terrain, sky = np.array((.004, .008, .010)), np.array((.023, .030, .057))
        image = Image(terrain + opacity[..., None]*(sky-terrain))
        image.valid[143:147, 485:495] = False
        recipe = Recipe(feather=3., matte_edges=True)
        expected = opacity > .5
        result = make_selection(image, 'reference', [], recipe, precomputed=(expected, 'fixture'))
        ordinary = make_selection(image, 'reference', [], replace(recipe, matte_edges=False), precomputed=(expected, 'fixture'))
        np.testing.assert_array_equal(result.sky, expected & image.valid)
        self.assertGreater(result.matte_pixels, 2000)
        self.assertTrue(np.all(result.alpha[~image.valid] == 0.))
        mixed = image.valid & (opacity > 0) & (opacity < 1)
        self.assertLess(np.max(np.abs(result.alpha[mixed] - opacity[mixed])), .018)
        self.assertGreater(np.mean(np.abs(ordinary.alpha[mixed] - opacity[mixed])), .025)
        np.testing.assert_allclose(result.alpha[:, 318:322], result.alpha[:, [10]*4], atol=2.e-6)
        wide = make_selection(image, 'reference', [], replace(recipe, feather=36.), precomputed=(expected, 'fixture'))
        np.testing.assert_allclose(wide.alpha[:, 10], opacity[:, 10], atol=.018)
        self.assertEqual(make_selection(image, 'reference', [], replace(recipe, edge_shift=1.),
                                       precomputed=(expected, 'fixture')).matte_pixels, 0)

    def test_seed_refinement_respects_coverage_and_tile_boundaries(self):
        image = Image(np.full((60, 700, 3), .05, 'f4'))
        image.valid[:, 332:334] = False
        labels = np.zeros(image.shape, np.int8)
        labels[25:35, 8:10] = labels[25:35, 326:331] = 1
        labels[25:35, 670:681] = 1
        refined = guide_seeds(image, np.zeros(image.shape, bool), labels)
        self.assertTrue(refined[30, 319:331].all())
        self.assertFalse(refined[:, 332:335].any())
        self.assertTrue(refined[30, 665:681].all())

    def test_reviewed_foreground_corrections_on_a_real_low_light_photograph(self):
        fixtures = Path(__file__).resolve().parents[1] / 'fixtures' / 'real'
        annotations = json.loads((fixtures/'sky-landmarks.json').read_text())
        entry = annotations['darkest-hour.jpg']
        image = load_image(fixtures/'darkest-hour.jpg')
        scale = np.array(image.shape[::-1])/annotations['annotation_dimensions']
        proposal = automatic_sky(image)
        strokes = [Stroke('frame', (np.asarray(polygon)*scale).tolist(), 1., 'ground', 'polygon')
                   for polygon in entry['foreground_corrections']]
        reviewed = make_selection(image, 'frame', strokes, Recipe(), precomputed=proposal)

        def votes(points, selection):
            xy = np.rint(np.asarray(points)*scale).astype(int)
            return selection[xy[:, 1], xy[:, 0]]

        self.assertTrue(votes(entry['sky'], proposal[0]).all())
        self.assertTrue(votes(entry['sky'], reviewed.sky).all())
        self.assertFalse(votes(entry['foreground'], reviewed.sky).any())
