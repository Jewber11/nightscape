"""Verify queued exports, reused presets, and recoverable partial results."""
from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from nightscape.engine.batch import BatchOptions, BatchSetup, plan_batch, read_batch_setup, run_batch, save_batch_setup
from nightscape.engine.core import Image, Job, ProcessingError
from nightscape.engine.io import export_image, load_image
from nightscape.engine.presets import read_scoped_preset, save_scoped_preset
from nightscape.engine.project import Mode, Project, Recipe, Role, atomic_json


def foreground_project(directory, *, resize=0):
    source = directory.parent / 'ground.tif'
    source.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        export_image(Image(np.full((34, 54, 3), .2, 'f4')), source, bits=32)
    project = Project()
    frame, = project.add([source])
    frame.role = Role.GROUND
    project.recipe = Recipe(mode=Mode.GROUND_ONLY, ground_reference=frame.id, automatic_mask=False, resize_width=resize)
    project.save(directory)
    return project


class BatchExports(unittest.TestCase):
    def test_mixed_queue_reuses_preset_without_rewriting_project_recipes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = foreground_project(root/'a'/'Same.nightscape')
            last = foreground_project(root/'b'/'Same.nightscape', resize=27)
            snapshots = [(project.root/'project.json').read_bytes() for project in (first, last)]
            preset_path = root/'Light.json'
            save_scoped_preset(preset_path, Recipe(adjustments={'Global': {'exposure': 1.}}), 'Global')
            options = BatchOptions(presets=(read_scoped_preset(preset_path),))
            missing = root/'Absent.nightscape'
            plan = plan_batch([first.root, missing, last.root, first.root], root/'output', options)
            self.assertEqual([item.image.name for item in plan.items], ['Same.tif', 'Absent.tif', 'Same-2.tif'])
            report = run_batch(plan)
            self.assertEqual(report['counts'], {'exported': 2, 'failed': 1})
            self.assertEqual(json.loads(Path(report['manifest']).read_text()), report)
            for index, project, width, saved in [(0, first, 54, snapshots[0]), (2, last, 27, snapshots[1])]:
                item = report['items'][index]
                data = load_image(item['output'])
                self.assertEqual(data.width, width)
                self.assertAlmostEqual(float(np.median(data.rgb[data.valid])), .4, places=4)
                receipt = json.loads(Path(item['receipt']).read_text())
                self.assertEqual(receipt['recipe']['ground_reference'], project.recipe.ground_reference)
                self.assertEqual(receipt['recipe']['resize_width'], project.recipe.resize_width)
                self.assertEqual(receipt['batch']['presets'][0]['sha256'], options.presets[0].digest)
                self.assertEqual((project.root/'project.json').read_bytes(), saved)
                self.assertFalse((project.root/'reports'/'last-export.json').exists())
            second_attempt = run_batch(plan)
            self.assertEqual(second_attempt['counts'], {'skipped': 2, 'failed': 1})

    def test_cancellation_preserves_completed_output_and_its_receipt(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            projects = [foreground_project(root/f'Panel {number}.nightscape').root for number in (1, 2, 3)]
            plan = plan_batch(projects, root/'exports')
            job = Job()
            def on_item(index, state):
                if index == 0 and state['status'] == 'exported':
                    job.cancel.set()
            report = run_batch(plan, job, on_item)
            self.assertTrue(report['cancelled'])
            self.assertEqual([item['status'] for item in report['items']], ['exported', 'cancelled', 'not run'])
            self.assertTrue(plan.items[0].image.is_file())
            self.assertTrue(plan.items[0].receipt.is_file())
            self.assertFalse(plan.items[1].image.exists())
            self.assertFalse(plan.items[2].image.exists())
            resumed = run_batch(plan)
            self.assertEqual(resumed['counts'], {'skipped': 1, 'exported': 2})

    def test_late_destination_collision_preserves_the_other_writers_file(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            project = foreground_project(root/'Test.nightscape')
            plan = plan_batch([project.root], root/'exports')
            target, = plan.items
            def race(message, _):
                if message.endswith('Writing output') and not target.image.exists():
                    target.image.write_bytes(b'previous output')
            report = run_batch(plan, Job(progress=race))
            self.assertEqual(report['counts'], {'skipped': 1})
            self.assertEqual(target.image.read_bytes(), b'previous output')
            self.assertFalse(target.receipt.exists())

    def test_batch_uses_saved_recipe_by_default_and_respects_locked_presets(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            project = foreground_project(root/'Test.nightscape')
            project.recipe.resize_width = 27
            project.recipe.locked = ['Foreground']
            project.autosave()
            saved = run_batch(plan_batch([project.root], root/'saved'))
            self.assertEqual(saved['items'][0]['export']['width'], 54)
            recover = BatchOptions(recover=True)
            recovered = run_batch(plan_batch([project.root], root/'recovered', recover))
            self.assertEqual(recovered['items'][0]['export']['width'], 27)
            preset_path = root/'Foreground.json'
            save_scoped_preset(preset_path, Recipe(adjustments={'Foreground': {'exposure': .5}}), 'Foreground')
            locked = replace(recover, presets=(read_scoped_preset(preset_path),))
            rejected = run_batch(plan_batch([project.root], root/'locked', locked))
            self.assertEqual(rejected['counts'], {'failed': 1})
            self.assertIn('locked Foreground', rejected['items'][0]['message'])
            atomic_json(preset_path, {'version': 1, 'scope': 'Sky', 'settings': {'star_overrides': {}}})
            with self.assertRaisesRegex(ProcessingError, 'portable finishing'):
                read_scoped_preset(preset_path)

    def test_saved_setup_preserves_order_and_allows_relative_paths(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            home = root/'Collection'
            project = foreground_project(home/'Sky.nightscape')
            path = home/'setup.json'
            preset = home/'Exposure.json'
            save_scoped_preset(preset, Recipe(adjustments={'Global': {'exposure': .5}}), 'Global')
            setup = BatchSetup((project.root,), home/'Export', presets=(preset,), product='foreground',
                               format='tiff16', sharpen=.25)
            save_batch_setup(path, setup)
            self.assertEqual(read_batch_setup(path), setup)
            record = json.loads(path.read_text())
            self.assertEqual(record['projects'], ['Sky.nightscape'])
            self.assertEqual(record['presets'], ['Exposure.json'])
            # Move the setup and presets together. The linked capture may still
            # live at the original path under the usual project rules.
            relocated = root/'Copied collection'
            copytree(home, relocated)
            saved = read_batch_setup(relocated/'setup.json')
            report = run_batch(saved.prepare())
            result, = report['items']
            self.assertEqual(Path(result['output']), relocated/'Export'/'Sky-foreground.tif')
            self.assertEqual(result['export']['output_sharpening'], .25)

    def test_private_queue_hides_names_and_diagnostics_in_shared_files(self):
        with TemporaryDirectory(prefix='unshared-') as temp:
            root = Path(temp)
            project = foreground_project(root/'unshared-location.nightscape')
            project.recipe.capture_notes = 'unshared-note'
            project.save(project.root)
            before = (project.root/'project.json').read_bytes()
            setup = BatchSetup((project.root, root/'unshared-missing.nightscape'), root/'output',
                               product='foreground', private=True)
            save_batch_setup(root/'setup.json', setup)
            self.assertEqual(read_batch_setup(root/'setup.json'), setup)
            live = []
            result = run_batch(setup.prepare(), on_item=lambda _, item: live.append(item))
            self.assertEqual(result['counts'], {'exported': 1, 'failed': 1})
            self.assertIn('unshared-missing', live[-1]['project'])
            self.assertTrue(live[-1]['message'])
            image, failed = result['items']
            self.assertEqual(image['output'], 'nightscape-001-foreground.tif')
            self.assertEqual(failed, {'output': 'nightscape-002-foreground.tif', 'status': 'failed'})
            self.assertTrue((setup.directory/image['output']).is_file())
            self.assertEqual(json.loads((setup.directory/result['manifest']).read_text()), result)
            self.assertNotIn('unshared', json.dumps(result))
            receipt = json.loads((setup.directory/image['receipt']).read_text())
            self.assertTrue(receipt['export']['private'])
            self.assertNotIn('unshared', json.dumps(receipt))
            self.assertNotIn('recipe', receipt)
            self.assertEqual((project.root/'project.json').read_bytes(), before)
