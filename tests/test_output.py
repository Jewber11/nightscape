"""Proof simulations, output ICC files, and final-size sharpening."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image as Pillow

from nightscape.engine.color import PrintProof, convert, profile_bytes, proof_preview, read_profile
from nightscape.engine.core import Image, Job, ProcessingError
from nightscape.engine.edit import output_sharpen
from nightscape.engine.io import export_image, load_image
from nightscape.engine.pipeline import Masters, processing_receipt
from nightscape.engine.project import Project


class PrintOutput(unittest.TestCase):
    def test_private_fits_preserves_pixels_but_omits_coordinates_and_capture_receipt(self):
        rgb = np.linspace(.1, .8, 12*13*3, dtype='f4').reshape(12, 13, 3)
        valid = np.ones(rgb.shape[:2], bool)
        valid[3, 4] = False
        image = Image(rgb, valid, sources=('unshared-source',),
                      metadata={'wcs': ['CRVAL1  =                131.0 / unshared-sky'],
                                'gps': {'latitude': 12, 'longitude': 34}})
        masters = Masters(None, None, None, report={'warnings': ['unshared-warning']})
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            project = Project(root=directory)
            project.recipe.capture_notes = 'unshared-note'
            full = directory/'normal.fits'
            original = processing_receipt(project, masters, export_image(image, full, bits=32))
            private = directory/'unshared-destination.fits'
            receipt = processing_receipt(project, masters, export_image(image, private, bits=32, private=True))
            shared = load_image(private)
            self.assertTrue(load_image(full).metadata['wcs'])
            self.assertEqual(shared.metadata['wcs'], [])
            self.assertNotIn(b'unshared', private.read_bytes()[:2880])
            np.testing.assert_array_equal(shared.valid, valid)
            np.testing.assert_array_equal(shared.rgb[valid], rgb[valid])
            self.assertEqual(set(receipt), {'schema', 'export'})
            self.assertTrue(receipt['export']['private'])
            self.assertNotIn('unshared', json.dumps(receipt))
            reports = directory/'reports'
            self.assertEqual(json.loads((reports/'last-export.json').read_text()), original)
            self.assertEqual(json.loads((reports/'last-private-export.json').read_text()), receipt)

    def test_rgb_proof_preserves_neutral_values_and_input(self):
        ramps = np.repeat(np.linspace(.03, .95, 25, dtype='f4')[None, :, None], 3, axis=2)
        original = ramps.copy()
        profile = profile_bytes('srgb')
        screen, _ = proof_preview(ramps, PrintProof(profile))
        marked, gamut = proof_preview(ramps, PrintProof(profile, gamut=True))
        np.testing.assert_allclose(screen, convert(ramps, 'linear', 'srgb'), atol=.002)
        np.testing.assert_array_equal(marked, screen)
        np.testing.assert_array_equal(ramps, original)
        self.assertFalse(gamut.any())

    def test_real_cmyk_gamut_and_paper(self):
        path = Path('/usr/share/color/icc/colord/FOGRA39L_coated.icc')
        if not path.is_file():
            self.skipTest('Requires the optional colord-data FOGRA39 coated print profile.')
        profile = read_profile(path)
        colors = np.array([[.4, .4, .4], [.02, .7, .02], [.85, .005, .02], [.015, .01, .85], [1., 1., 1.]], 'f4')
        relative = PrintProof(profile, gamut=True)
        proof, gamut = proof_preview(colors, relative)
        paper, paper_gamut = proof_preview(colors, replace(relative, paper=True))
        np.testing.assert_array_equal(gamut, [False, True, True, True, False])
        np.testing.assert_array_equal(paper_gamut, gamut)
        self.assertTrue(np.all(paper[-1] < proof[-1] - .015))
        self.assertGreater(np.linalg.norm(proof[3] - convert(colors, 'linear', 'srgb')[3]), .1)

    def test_custom_tiff_icc_round_trip_and_proof_independence(self):
        y, x = np.mgrid[:20, :51]
        rgb = np.stack((.16+x*.004, .2+y*.008, .18+x*.002), axis=-1).astype('f4')
        valid = np.ones(x.shape, bool)
        valid[3:7, 4:12] = False
        image = Image(rgb, valid)
        output_icc = profile_bytes('linear')
        with TemporaryDirectory() as temp:
            output = Path(temp)/'custom.tif'
            preview = proof_preview(rgb, PrintProof(profile_bytes('srgb'), gamut=True))[0]
            receipt = export_image(image, output, output_icc=output_icc)
            with Pillow.open(output) as check:
                self.assertEqual(check.info['icc_profile'], output_icc)
            opened = load_image(output)
            np.testing.assert_array_equal(opened.valid, valid)
            np.testing.assert_allclose(opened.rgb[valid], rgb[valid], atol=2.e-5)
            self.assertGreater(np.max(np.abs(preview[valid] - opened.rgb[valid])), .12)
            self.assertEqual(receipt['output_icc']['intent'], 'relative')
            self.assertEqual(receipt['clipped_components'], 0)
            with self.assertRaisesRegex(ProcessingError, '16-bit photographic TIFF'):
                export_image(image, output, 32, output_icc=output_icc)

    def test_output_sharpen_preserves_validity_and_acts_on_final_pixels(self):
        rgb = np.empty((205, 135, 3), 'f4')
        rgb[:97] = (.3, .2, .1)
        rgb[97:] = (.6, .42, .3)
        valid = np.ones(rgb.shape[:2], bool)
        valid[20:35, 43:80] = False
        image = Image(rgb, valid)
        edited = output_sharpen(image, .8, Job())
        self.assertIs(output_sharpen(image, 0., Job()), image)
        self.assertEqual(edited.shape, image.shape)
        np.testing.assert_array_equal(edited.valid, image.valid)
        np.testing.assert_allclose(edited.rgb[19:36], image.rgb[19:36], atol=1.e-7)
        self.assertTrue((edited.rgb[96] < image.rgb[96]).all())
        self.assertTrue((edited.rgb[97] > image.rgb[97]).all())
        np.testing.assert_allclose(edited.rgb[97, :, 0]/edited.rgb[97, :, 1], rgb[97, :, 0]/rgb[97, :, 1], atol=1.e-6)
        np.testing.assert_array_equal(image.rgb[valid], rgb[valid])
        with TemporaryDirectory() as temp:
            output = Path(temp)/'sharpened.tif'
            receipt = export_image(image, output, sharpen=.8)
            self.assertEqual(receipt['output_sharpening'], .8)
            loaded = load_image(output)
            np.testing.assert_allclose(loaded.rgb[loaded.valid], edited.rgb[edited.valid], atol=3.e-5)
            with self.assertRaisesRegex(ProcessingError, 'rendered photographic export'):
                export_image(image, output, 32, sharpen=.8)
