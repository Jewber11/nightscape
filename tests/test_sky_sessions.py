"""Independent session selection and background-safe stellar normalization."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fixtures.scenarios import sessions
from nightscape.engine.core import Job, ProcessingError
from nightscape.engine.importing import suggest
from nightscape.engine.pipeline import process, render
from nightscape.engine.project import Frame, load_project
from nightscape.engine.sky_sessions import capture_session, separate_sessions


class ObservingSessions(unittest.TestCase):
    def test_bright_sky_exposure_and_throughput_are_independent_and_terrain_stays_anchored(self):
        with TemporaryDirectory() as directory:
            project = load_project(sessions(Path(directory)))
            finished = process(project)
            first, bright, obscured, short = [frame.id for frame in project.frames]
            self.assertEqual(set(finished.sky.image.sources), {first, bright, obscured, short})
            self.assertEqual(set(finished.ground.image.sources), {first, bright})
            self.assertEqual(finished.report['capture_sessions']['foreground']['excluded_sources'], [obscured, short])
            records = finished.report['quality']
            self.assertGreater(records[bright]['background'], records[first]['background']*3.5)
            expected = {bright: (1., 1., 1.), obscured: (.48, .48, 1/.48), short: (.40, 1., 2.5)}
            for id_, (flux, throughput, gain) in expected.items():
                summary = records[id_]['stellar_throughput']
                self.assertGreater(summary['accepted_apertures'], 30)
                self.assertAlmostEqual(summary['relative_stellar_flux'], flux, delta=.004)
                self.assertAlmostEqual(summary['relative_throughput'], throughput, delta=.004)
                self.assertAlmostEqual(summary['applied_gain'], gain, delta=.012)
            self.assertFalse(records[bright]['review'])
            self.assertFalse(records[short]['review'])
            self.assertIn('lower exposure-adjusted stellar throughput', records[obscured]['review'])
            no_gain = process(replace(project, recipe=replace(project.recipe, normalize_sky=False)))
            ground = finished.selection.alpha == 0
            np.testing.assert_array_equal(render(finished, project.recipe).rgb[ground],
                                          render(no_gain, project.recipe).rgb[ground])
            throughout = process(replace(project, recipe=replace(project.recipe, ground_session_only=False)))
            self.assertEqual(set(throughout.ground.image.sources), {first, bright, obscured, short})
            self.assertGreater(float(np.median(throughout.ground.image.rgb[219:, :, 0] -
                                               finished.ground.image.rgb[219:, :, 0])), .06)

    def test_response_mixing_requires_an_override_and_preserves_review_state(self):
        with TemporaryDirectory() as directory:
            project = load_project(sessions(Path(directory)))
            first, bright, obscured, short = project.frames
            first.metadata['camera_model'] = ''
            obscured.metadata['camera_model'] = 'Alternative camera'
            short.metadata['filter'] = 'Separate emission filter'
            with self.assertRaisesRegex(ProcessingError, 'Camera models.*Filter identities'):
                process(project)
            # An explicitly mixed response can contribute without claiming a throughput measurement.
            project.recipe.allow_mixed_sky_response = True
            first.metadata['camera_model'] = bright.metadata['camera_model']
            result = process(project)
            self.assertTrue(result.report['sky_response']['reviewed_mixing'])
            self.assertEqual(len(result.sky.image.sources), 4)
            for frame in (obscured, short):
                measurement = result.report['quality'][frame.id]['stellar_throughput']
                self.assertEqual(measurement['applied_gain'], 1.)
                self.assertIsNone(measurement['relative_throughput'])
                self.assertIn('different known responses', measurement['reason'])
            project.recipe.allow_mixed_sky_response = False
            project.recipe.sky_reference_only = True
            reference_only = process(project)
            self.assertEqual(reference_only.sky.image.sources, (first.id,))
            self.assertEqual(set(reference_only.ground.image.sources), {first.id, bright.id})

    def test_clock_labels_use_the_recorded_night_and_can_be_edited_independently_of_panels(self):
        first = Frame('one', 'test.tif', {}, metadata={'capture_time': '2026-08-16T23:20:00-04:00'})
        second = replace(first, id='two', metadata={'capture_time': '2026:08:17 02:12:00', 'timezone': '-04:00'})
        third = replace(first, id='three', metadata={'capture_time': '2026-08-18T01:00:00+02:00'})
        self.assertEqual(capture_session(first, first.metadata).name, '2026-08-16')
        self.assertFalse(separate_sessions(capture_session(first, first.metadata), capture_session(second, second.metadata)))
        self.assertTrue(separate_sessions(capture_session(first, first.metadata), capture_session(third, third.metadata)))
        self.assertEqual(capture_session(first, {'capture_time': '2026-08-16'}).origin, 'unknown')
        with TemporaryDirectory() as directory:
            project = load_project(sessions(Path(directory)))
            for frame in project.frames:
                frame.session = ''
                frame.group = 'Optical calibration A'
            suggestions = {item.frame: item for item in suggest(project, project.frames, Job())}
            self.assertEqual(suggestions[project.frames[0].id].session, '2026-08-16')
            self.assertEqual(suggestions[project.frames[1].id].session, '2026-08-16')
            self.assertEqual(suggestions[project.frames[2].id].session, '2026-08-18')
            self.assertEqual(project.frames[0].group, 'Optical calibration A')
