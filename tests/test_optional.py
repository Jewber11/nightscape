"""Real tool smoke tests are enabled by explicitly provided local fixtures."""
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
from threading import Timer
import unittest

from nightscape.engine.core import Cancelled, Job, ProcessingError
from nightscape.engine.external import GraXpert, RCAstro, ToolRequest, find_tool, invoke
from nightscape.engine.io import load_image
from nightscape.engine.mosaic import Hugin, assemble, validate_renderer
from nightscape.engine.photometry import Astrometry
from nightscape.engine.project import load_project


class ExternalRunner(unittest.TestCase):
    def test_cancel_cleans_owned_process_group(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'must not be written'
            script = ('import subprocess,sys,time; '
                      'subprocess.Popen([sys.executable,"-c","import pathlib,sys,time;time.sleep(2);pathlib.Path(sys.argv[1]).touch()",sys.argv[1]]); '
                      'time.sleep(10)')
            job = Job()
            timer = Timer(.20, job.cancel.set)
            timer.start()
            start = monotonic()
            try:
                with self.assertRaises(Cancelled):
                    invoke([sys.executable, '-c', script, str(path)], job)
            finally:
                timer.cancel()
            self.assertLess(monotonic()-start, 1.5)
            self.assertFalse(path.exists())

    def test_bad_status_is_useful(self):
        with self.assertRaisesRegex(ProcessingError, 'status 3.*fixture diagnostic'):
            invoke([sys.executable, '-c', 'raise SystemExit((print("fixture diagnostic"),3)[1])'])


class RealBackends(unittest.TestCase):
    def test_hugin(self):
        project = os.environ.get('NIGHTSCAPE_HUGIN_PROJECT')
        if not project or not find_tool('nona'):
            self.skipTest('Requires installed Hugin and NIGHTSCAPE_HUGIN_PROJECT with overlapping named panels.')
        with tempfile.TemporaryDirectory() as folder:
            validate_renderer(Hugin(), Path(folder), check_pose=True)
        with tempfile.TemporaryDirectory() as folder:
            result = assemble(load_project(project), folder, fov=float(os.environ.get('NIGHTSCAPE_HUGIN_FOV', 70)))
            self.assertTrue(result.image.valid.any())
            self.assertTrue((result.directory/'sky.pto').is_file())
            self.assertTrue((result.directory/'ground.pto').is_file())
            review = result.report['seam_review']
            self.assertTrue((result.directory/review['image']).is_file())
            self.assertGreater(review['sky']['overlap_samples'], 0)

    def test_astrometry(self):
        path = os.environ.get('NIGHTSCAPE_SOLVER_IMAGE')
        if not path or not find_tool('solve-field'):
            self.skipTest('Requires solve-field, local indexes, and NIGHTSCAPE_SOLVER_IMAGE.')
        image = load_image(path)
        solution, report = Astrometry().solve(image, config=os.environ.get('NIGHTSCAPE_SOLVER_CONFIG'))
        self.assertTrue(solution.cards)
        self.assertGreater(report['candidate_stars'], 11)

    def test_graxpert(self):
        path, model = os.environ.get('NIGHTSCAPE_EXTERNAL_IMAGE'), os.environ.get('NIGHTSCAPE_GRAXPERT_MODEL')
        if not path or not model or not find_tool('GraXpert', 'GraXpert-linux', 'graxpert'):
            self.skipTest('Requires GraXpert, a local model version, and NIGHTSCAPE_EXTERNAL_IMAGE.')
        image = load_image(path)
        tool = GraXpert()
        for operation in ('background-extraction', 'denoising'):
            with self.subTest(operation=operation):
                result = tool.run(image, ToolRequest(operation, model))
                self.assertEqual(result.image.shape, image.shape)
                if operation == 'background-extraction':
                    self.assertIsNotNone(result.background)

    def test_rc_astro(self):
        path = os.environ.get('NIGHTSCAPE_EXTERNAL_IMAGE')
        if not path or not find_tool('rc-astro'):
            self.skipTest('Requires a separately licensed RC Astro CLI and NIGHTSCAPE_EXTERNAL_IMAGE.')
        tool = RCAstro()
        operations = tool.probe().operations
        if not operations:
            self.skipTest('No successfully licensed and supported RC Astro operation detected.')
        image = load_image(path)
        for code in operations:
            with self.subTest(operation=code):
                result = tool.run(image, ToolRequest(code))
                self.assertEqual(result.image.shape, image.shape)
                self.assertEqual(result.image.domain, 'linear')
