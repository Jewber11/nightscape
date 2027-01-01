"""Measured star profiles, anchored eligibility, and composite isolation."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from nightscape.engine.core import Coordinates, Image, Job, Space
from nightscape.engine.edit import astronomical, star_signal
from nightscape.engine.io import export_image
from nightscape.engine.numerics import blur_valid
from nightscape.engine.pipeline import process, render
from nightscape.engine.project import Project, Recipe, Stroke, from_state
from nightscape.engine.stellar import mix_glow, reduce_stars


def night_field():
    yy, xx = np.indices((150, 220))
    base = np.stack((.039+.00007*xx, .03+.00009*yy, .028+.0001*(xx+yy)), axis=-1)
    positions = [(44.3, 50.6, 1.65, .29), (188., 41., 1.35, 1.17), (70.2, 103.4, 1.4, .014),
                 (145., 106., 1.4, .18), (151.8, 106., 1.4, .16), (22., 106., 1.42, .26)]
    rgb = base.copy()
    for x, y, sigma, scale in positions:
        core = scale*np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2))
        rgb += core[..., None]*np.array([.75, 1., 1.16])
    valid = np.ones(base.shape[:2], bool)
    valid[105:108, 27:30] = False
    return Image(rgb, valid, Coordinates(Space.SKY, 'sky-frame')), base, xx, yy


class StellarFinishing(unittest.TestCase):
    def test_measured_contraction_preserves_flux_centroid_and_surroundings(self):
        image, base, xx, yy = night_field()
        unchanged, _ = reduce_stars(image, 0., .4, (), None, Job())
        self.assertIs(unchanged, image.rgb)
        reduced, receipt = reduce_stars(image, 1., .4, (), None, Job())
        self.assertEqual(receipt['reduced'], 1)
        radius2 = (xx-44.3)**2 + (yy-50.6)**2
        nearby = radius2 < 8**2
        np.testing.assert_array_equal(reduced[~nearby], image.rgb[~nearby])
        np.testing.assert_allclose((reduced-image.rgb).sum(axis=(0, 1), dtype='f8'), 0., atol=2.e-6)
        raw, compact = (values[nearby]-base[nearby] for values in (image.rgb, reduced))
        old_width = np.sqrt(radius2[nearby] @ raw / raw.sum(axis=0))
        new_width = np.sqrt(radius2[nearby] @ compact / compact.sum(axis=0))
        self.assertTrue(np.all(new_width < .85*old_width))
        for component in (xx, yy):
            old_center = component[nearby] @ raw / raw.sum(axis=0)
            new_center = component[nearby] @ compact / compact.sum(axis=0)
            np.testing.assert_allclose(new_center, old_center, atol=.1)

    def test_manual_include_bypasses_flux_threshold_and_exclude_reaches_glow(self):
        image, _, xx, yy = night_field()
        records = [{'point': [70.2, 103.4], 'include': True}, {'point': [44.3, 50.6], 'include': False}]
        faint = ((xx-70.2)**2+(yy-103.4)**2) < 6**2
        bright = ((xx-44.3)**2+(yy-50.6)**2) < 7**2
        changed, receipt = reduce_stars(image, 1., .4, records, None, Job())
        self.assertEqual(receipt['reduced'], 1)
        self.assertFalse(np.array_equal(changed[faint], image.rgb[faint]))
        np.testing.assert_array_equal(changed[bright], image.rgb[bright])
        signal, _ = star_signal(image, .4, records)
        self.assertGreater(float(signal[faint].max()), .5)
        self.assertEqual(float(signal[bright].max()), 0.)
        recipe = Recipe(adjustments={'Stars': {'glow': .5, 'glow_threshold': .4, 'glow_radius': 2.}},
                        star_overrides={'sky-frame': records})
        finished, _, _ = astronomical(image, recipe.values('Sky'), recipe, recipe.values('Stars'), None, Job())
        np.testing.assert_array_equal(finished.rgb[bright], image.rgb[bright])
        self.assertGreater(float(np.sum(finished.rgb[faint] - image.rgb[faint])), .001)
        other = replace(image, coordinates=Coordinates(Space.SKY, 'other-reference'))
        other_finished, _, _ = astronomical(other, recipe.values('Sky'), recipe, recipe.values('Stars'), None, Job())
        self.assertGreater(float(np.sum(other_finished.rgb[bright]-other.rgb[bright])), .001)

    def test_composite_render_keeps_solid_terrain_unchanged(self):
        image, _, _, _ = night_field()
        image.rgb[133:] = .008
        image.valid[133:] = True
        image.rgb[140:144, 90:94] = .67
        with TemporaryDirectory() as temp:
            path = Path(temp)/'scene.tif'
            export_image(image, path, bits=32)
            project = Project()
            frame, = project.add([path])
            project.recipe.automatic_mask = False
            project.recipe.feather = 0.
            project.strokes.append(Stroke(frame.id, [[0, 133], [219, 133], [219, 149], [0, 149]], 1.,
                                          'ground', 'polygon'))
            masters = process(project)
            original = render(masters, project.recipe)
            project.recipe.adjustments['Stars'] = {'star_reduction': 1., 'reduction_threshold': .4}
            project.recipe.star_overrides[frame.id] = [{'point': [70.2, 103.4], 'include': True}]
            reopened = from_state(project.state())
            finished = render(masters, reopened.recipe)
            np.testing.assert_array_equal(finished.rgb[133:], original.rgb[133:])
            self.assertGreaterEqual(finished.metadata['star_reduction']['reduced'], 1)
            self.assertGreater(np.max(np.abs(finished.rgb[:130]-original.rgb[:130])), .03)

    def test_wide_glow_crosses_tiles_and_preserves_validity(self):
        y, x = np.indices((325, 510))
        core = np.exp(-((x-318.8)**2+(y-143.2)**2)/(2*1.6**2)).astype('f4')
        valid = (y < 206) & ((x-344)**2+(y-179)**2 > 6**2)
        rgb = np.full((*x.shape, 3), .04, 'f4')
        signals = np.where(valid[..., None], core[..., None]*np.array([.4, .55, .6], 'f4'), 0.)
        selection = np.clip((201-y)/28, 0., 1.).astype('f4')
        values = Recipe().values('Stars') | {'glow': .65, 'glow_radius': 44., 'glow_softness': .7,
                                             'star_protection': .75}
        eligible = signals*selection[..., None]
        guard = 1-values['star_protection']*core
        for redistribution in (0., .5, 1.):
            with self.subTest(redistribution=redistribution):
                values['glow_redistribution'] = redistribution
                removed = eligible*guard[..., None]*redistribution
                source = eligible*(1-redistribution) + removed
                small = blur_valid(source, valid, 22)
                wide = blur_valid(blur_valid(source, valid, 44), valid, 44)
                halo = (.3*small + .7*wide)*guard[..., None]*selection[..., None]
                halo = np.where(valid[..., None], halo/(1+rgb), 0)
                if redistribution == 1.:
                    halo *= (removed.sum(axis=(0, 1), dtype='f8')/halo.sum(axis=(0, 1), dtype='f8')).astype('f4')
                expected = rgb + .65*(halo - removed)
                actual = mix_glow(rgb, valid, core, signals, selection, values, Job())
                np.testing.assert_allclose(actual, expected, atol=2.e-7)
                np.testing.assert_array_equal(actual[~valid], rgb[~valid])
                self.assertGreater(float(np.max(actual[144:, 320:340]-rgb[144:, 320:340])), 1.e-5)
                if redistribution == 1.:
                    np.testing.assert_allclose(np.sum(actual-rgb, axis=(0, 1), dtype='f8'), 0, atol=1.7e-5)
