"""Native Qt smoke tests exercised through the same window and job handlers."""
import json
import os
from pathlib import Path
from shutil import copytree
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt6.QtCore import QPoint, QSettings, Qt, QTimer
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (QApplication, QCheckBox, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QLineEdit,
                             QPushButton, QToolButton)

from fixtures.generate import generate
from fixtures.scenarios import emission, red_nebula, sessions
from nightscape.desktop.batch import BatchExportDialog
from nightscape.desktop.window import Window, theme
from nightscape.engine.color import profile_bytes
from nightscape.engine.edit import EDIT_ORDER, output_mapping
from nightscape.engine.geometry import detect_stars
from nightscape.engine.io import load_image
from nightscape.engine.lens_profiles import LensProfile
from nightscape.engine.project import atomic_json, fingerprint


class Desktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(cls.root/'qt-settings'))
        cls.app = QApplication.instance() or QApplication([])
        theme(cls.app)
        cls.fixture = generate(cls.root/'inputs', 520, 326, 5)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.window = Window()
        self.window.resize(1366, 768)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()

    def wait(self):
        deadline = time.monotonic() + 35
        while self.window.future or self.window.proof_future or self.window.render_timer.isActive():
            if time.monotonic() > deadline:
                self.fail(self.window.statusBar().currentMessage())
            QTest.qWait(25)

    def test_import_mask_stack_edit_export_reopen(self):
        w = self.window
        paths = sorted((self.root/'inputs').glob('Night sky *.tif'))
        before = [fingerprint(path)['sha256'] for path in paths]
        w.import_paths(paths)
        self.wait()
        self.assertEqual(len(w.project.frames), 5)
        self.assertIsNotNone(w.preview_source)
        w.stage_buttons['Stack'].click()
        self.wait()
        w.viewport.setFocus()
        QTest.keyClick(w.viewport, Qt.Key.Key_B)
        self.wait()
        self.assertEqual(w.viewport.mode, 'Sky brush')
        point = w.viewport.client_point(210, 81).toPoint()
        QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=point)
        self.wait()
        self.assertEqual(len(w.project.strokes), 1)
        self.assertEqual(w.project.strokes[0].anchor, w.project.recipe.ground_reference)
        w.recipe_controls['matte_edges'].setChecked(True)
        self.wait()
        w.set_combo(w.overlay_choice, 'Blend alpha')
        w.update_overlay()
        self.assertFalse(w.viewport.overlay.isNull())
        screenshots = os.environ.get('NIGHTSCAPE_SCREENSHOTS')
        if screenshots:
            w.viewport.fit()
            w.grab().save(str(Path(screenshots)/'stack-setup.png'))
        w.stack_button.click()
        self.wait()
        self.assertIsNotNone(w.masters, w.statusBar().currentMessage())
        self.assertEqual(w.viewport_label.text(), '520 × 326')
        original = w.displayed.rgb.copy()
        value = w.adjustments['exposure'][0].spin
        value.setValue(.55)
        self.wait()
        self.assertAlmostEqual(float(np.median(w.displayed.rgb[w.displayed.valid] / original[w.displayed.valid])),
                               float(np.exp2(.55)), delta=.0001)
        w.undo_action.trigger()
        self.wait()
        np.testing.assert_allclose(w.displayed.rgb, original, atol=3.e-7)
        w.redo_action.trigger()
        self.wait()
        self.assertEqual(w.project.recipe.values('Global')['exposure'], .55)
        expected_order = [EDIT_ORDER[1], EDIT_ORDER[0], *EDIT_ORDER[2:]]

        def reorder():
            modal = self.app.activeModalWidget()
            move = next(item for item in modal.findChildren(QPushButton) if item.text() == 'Move later')
            move.click()
            modal.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

        QTimer.singleShot(0, reorder)
        w.edit_order_dialog()
        self.wait()
        self.assertEqual(w.project.recipe.edit_order['Global'], expected_order)
        w.undo_action.trigger()
        self.wait()
        self.assertNotIn('Global', w.project.recipe.edit_order)
        w.redo_action.trigger()
        self.wait()
        self.assertEqual(w.project.recipe.edit_order['Global'], expected_order)
        if screenshots:
            w.viewport.fit()
            w.grab().save(str(Path(screenshots)/'editor.png'))
        destination = self.root/'Desktop export.tif'
        self.assertTrue(w.export_to(destination))
        self.wait()
        self.assertTrue(load_image(destination).metadata['embedded_icc'])
        self.assertEqual(load_image(destination).shape, (326, 520))
        np.testing.assert_allclose(load_image(destination).rgb[w.displayed.valid], np.clip(w.displayed.rgb[w.displayed.valid], 0, 1),
                                   atol=6.e-5)
        root = self.root/'Qt workflow.nightscape'
        w.project.save(root)
        w.open_project(root)
        self.wait()
        self.assertEqual(len(w.project.strokes), 1)
        self.assertEqual(w.project.recipe.values('Global')['exposure'], .55)
        self.assertEqual(w.project.recipe.edit_order['Global'], expected_order)
        self.assertTrue(w.project.recipe.matte_edges)
        self.assertEqual(before, [fingerprint(path)['sha256'] for path in paths])
        self.assertLessEqual(w.width(), 1366)
        self.assertLessEqual(w.height(), 768)

    def test_lock_and_real_single_frame(self):
        w = self.window
        w.import_paths([Path('fixtures/real/darkest-hour.jpg').resolve()])
        self.wait()
        self.assertIsNotNone(w.preview_source)
        self.assertEqual(w.preview_source.shape, (1600, 2560))
        self.assertIn('reduced processing latitude', w.preview_source.metadata['warning'])
        w.scope_tabs.setCurrentIndex(1)
        w.lock.setChecked(True)
        self.assertIn('Sky', w.project.recipe.locked)
        w.set_adjustment('exposure', 1.)
        self.assertEqual(w.project.recipe.values('Sky')['exposure'], 0.)
        w.lock.setChecked(False)
        w.set_adjustment('exposure', .5)
        self.assertEqual(w.project.recipe.values('Sky')['exposure'], .5)

    def test_signed_ha_preview_and_continuum_edit_survive_without_restack(self):
        folder = self.root/'ha-preview'
        folder.mkdir()
        emission(folder)
        directory = folder/'Registered Ha simulation.nightscape'
        w = self.window
        w.open_project(directory)
        self.wait()
        w.scope_tabs.setCurrentIndex(1)
        w.set_adjustment('ha_amount', 0.)
        w.start_stack()
        self.wait()
        self.assertIsNotNone(w.masters, w.statusBar().currentMessage())
        w.choose_product('ha-signal')
        self.wait()
        pixels = w.displayed.rgb.copy()
        self.assertIn('blue negative', w.view_info.text())
        masters = w.masters
        w.adjustments['ha_continuum'][0].spin.setValue(1.15)
        self.wait()
        self.assertIs(masters, w.masters)
        self.assertGreater(np.max(np.abs(w.displayed.rgb-pixels)), .005)
        w.undo_action.trigger()
        self.wait()
        np.testing.assert_array_equal(w.displayed.rgb, pixels)
        w.redo_action.trigger()
        self.wait()
        w.save_project()
        w.open_project(directory)
        self.wait()
        self.assertAlmostEqual(w.project.recipe.values('Sky')['ha_continuum'], 1.15)
        self.assertEqual(w.project.recipe.values('Sky')['ha_amount'], 0.)

    def test_rgb_continuum_clicks_match_cropped_sky_and_reopen_as_reviewed_fit(self):
        folder = self.root/'rgb-red-preview'
        folder.mkdir()
        directory = red_nebula(folder)
        expected = np.load(folder/'red-nebula-truth.npz')['points'][:6]
        w = self.window
        w.open_project(directory)
        self.wait()
        w.scope_tabs.setCurrentIndex(1)
        w.set_recipe('crop', [.06, .04, .96, .94], 'Crop')
        w.set_recipe('rotation', 4., 'Rotation')
        w.set_recipe('resize_width', 300, 'Resize')
        w.start_stack()
        self.wait()
        self.assertIsNotNone(w.masters, w.statusBar().currentMessage())
        w.red_pick_button.click()
        self.wait()
        image = w.masters.sky.image
        matrix, _ = output_mapping(image, w.project.recipe)
        inverse = np.linalg.inv(matrix)
        for point in expected:
            x, y = inverse[:2, :2] @ point + inverse[:2, 2]
            QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=w.viewport.client_point(x, y).toPoint())
            self.wait()
        anchor = image.coordinates.anchor
        np.testing.assert_allclose(w.project.recipe.red_samples[anchor], expected, atol=1.)
        self.assertEqual(len(w.viewport.markers), len(expected))
        w.red_mask_button.click()
        self.wait()
        self.assertEqual(w.product, 'red-emission')
        self.assertIn('reviewed continuum', w.view_info.text())
        self.assertGreater(w.displayed.rgb.max(), .15)
        w.red_clear_button.click()
        self.wait()
        self.assertIn('automatic continuum', w.view_info.text())
        w.undo_action.trigger()
        self.wait()
        self.assertIn('reviewed continuum', w.view_info.text())
        w.save_project()
        w.open_project(directory)
        self.wait()
        np.testing.assert_allclose(w.project.recipe.red_samples[anchor], expected, atol=1.)

    def test_lens_profile_controls_apply_undo_reopen_and_export(self):
        base = Path('fixtures/sample/Nightscape Example.nightscape').resolve()
        directory = self.root/'Optical setup.nightscape'
        copytree(base, directory)
        profile = LensProfile('Test lens', '', '', None, 360/226, .66, 'Rectilinear', -.04, .012,
                              {'validation_rms_px': .07})
        source = self.root/'Existing lens.json'
        exported = self.root/'Exported profile.json'
        atomic_json(source, profile.state())
        w = self.window
        w.open_project(directory)
        self.wait()
        load = next(control for control in w.findChildren(QPushButton) if control.text() == 'Load profile…')
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(source), '')):
            load.click()
        self.assertEqual(w.project.recipe.lens_profile, profile.state())
        self.assertEqual(w.project.recipe.sky_alignment, 'Camera rotation')
        self.assertFalse(w.recipe_controls['lens_k1'].isEnabled())
        self.assertIn('0.07 px', w.lens_profile_status.text())
        w.clear_lens_button.click()
        self.assertTrue(w.recipe_controls['lens_k1'].isEnabled())
        w.undo_action.trigger()
        self.assertEqual(w.project.recipe.lens_profile, profile.state())
        w.save_project()
        w.open_project(directory)
        self.wait()
        self.assertEqual(w.project.recipe.lens_profile, profile.state())
        self.assertTrue(w.export_lens_button.isEnabled())
        with patch.object(QFileDialog, 'getSaveFileName', return_value=(str(exported), '')):
            w.export_lens_button.click()
        self.assertEqual(json.loads(exported.read_text()), profile.state())

    def test_capture_session_controls_preserve_independent_foreground_and_persist_on_reopen(self):
        folder = self.root/'observing-sessions'
        folder.mkdir()
        directory = sessions(folder)
        w = self.window
        w.open_project(directory)
        self.wait()
        found = {}

        def label_capture():
            dialog = self.app.activeModalWidget()
            try:
                field = next(item for item in dialog.findChildren(QLineEdit) if item.toolTip().startswith('Set an observing-session'))
                found['previous'] = field.text()
                field.setText('ridge 1')
            except Exception as error:
                found['error'] = str(error)
            finally:
                dialog.accept()

        QTimer.singleShot(0, label_capture)
        w.metadata_dialog()
        self.wait()
        self.assertNotIn('error', found)
        self.assertEqual(found['previous'], 'Ridge 1')
        w.start_stack()
        self.wait()
        self.assertEqual(len(w.masters.sky.image.sources), 4)
        self.assertEqual(len(w.masters.ground.image.sources), 2)
        self.assertIn('ridge 1', w.frame_summary.text())
        w.enter_stack()
        self.wait()
        toggle = next(item for item in w.findChildren(QToolButton) if item.text() == 'Registration and resources')
        toggle.setChecked(True)
        w.recipe_controls['ground_session_only'].click()
        self.assertFalse(w.project.recipe.ground_session_only)
        w.start_stack()
        self.wait()
        self.assertEqual(len(w.masters.ground.image.sources), 4)
        w.save_project()
        w.open_project(directory)
        self.wait()
        self.assertFalse(w.project.recipe.ground_session_only)
        self.assertEqual(w.project.frames[0].session, 'ridge 1')

    def test_panorama_dialog_exposes_time_level_crop_and_sky_gradient_controls(self):
        w = self.window
        w.import_paths(sorted((self.root/'inputs').glob('Night sky *.tif'))[:2])
        self.wait()
        for frame, name in zip(w.project.frames, ('West', 'East')):
            frame.group = name
        observed = {}

        def inspect():
            dialog = self.app.activeModalWidget()
            try:
                time = next(field for field in dialog.findChildren(QLineEdit)
                            if field.placeholderText() == 'Use capture time if blank')
                time.setText('2026-08-12T04:25:00Z')
                level = next(field for field in dialog.findChildren(QCheckBox) if field.text() == 'Estimate horizon level')
                level.setChecked(True)
                gradients = next(field for field in dialog.findChildren(QCheckBox)
                                 if field.text() == 'Match smooth sky gradients')
                observed['gradient_default'] = gradients.isChecked()
                gradients.click()
                observed['gradient_off'] = not gradients.isChecked()
                bounds = {field.accessibleName().split()[0]: field.value() for field in dialog.findChildren(QDoubleSpinBox)
                          if field.accessibleName().endswith('panorama crop bound')}
                observed.update(value=time.text(), level=level.isChecked(), bounds=bounds, size=dialog.size())
            except Exception as error:
                observed['error'] = str(error)
            finally:
                dialog.reject()

        QTimer.singleShot(0, inspect)
        w.mosaic_dialog()
        self.assertNotIn('error', observed)
        self.assertEqual(observed['value'], '2026-08-12T04:25:00Z')
        self.assertTrue(observed['level'])
        self.assertTrue(observed['gradient_default'])
        self.assertTrue(observed['gradient_off'])
        self.assertEqual(observed['bounds'], {'Left': 0., 'Top': 0., 'Right': 100., 'Bottom': 100.})
        self.assertLessEqual(observed['size'].width(), 1366)
        self.assertLessEqual(observed['size'].height(), 768)

    def test_star_mark_undo_and_reopen_after_output_geometry(self):
        w = self.window
        w.import_paths(sorted((self.root/'inputs').glob('Night sky *.tif'))[:3])
        self.wait()
        w.start_stack()
        self.wait()
        self.assertIsNotNone(w.masters.sky, w.statusBar().currentMessage())
        epoch = w.epoch
        w.enter_edit()
        w.scope_tabs.setCurrentIndex(3)
        w.set_adjustment('star_reduction', .65)
        w.set_recipe('crop', [.06, .08, .95, .9], 'crop')
        w.set_recipe('rotation', 7., 'rotation')
        w.set_recipe('resize_width', 390, 'resize')
        self.wait()
        dock = w.scroll.viewport()
        edge = w.star_select_buttons[-1].mapTo(dock, QPoint(w.star_select_buttons[-1].width(), 0))
        self.assertLessEqual(edge.x(), dock.width())
        w.star_select_buttons[1].click()
        self.wait()
        self.assertEqual(w.viewport.mode, 'Exclude star')
        self.assertEqual(w.product, 'sky')
        reference = w.masters.sky.image
        matrix, shape = output_mapping(reference, w.project.recipe)
        inverse = np.linalg.inv(matrix)
        native = detect_stars(reference).points
        targets = native @ inverse[:2, :2].T + inverse[:2, 2]
        height, width = shape
        index = next(index for index, (x, y) in enumerate(targets)
                     if 15 < x < width-15 and 15 < y < height-15)
        w.viewport.fit()
        QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=w.viewport.client_point(*targets[index]).toPoint())
        self.wait()
        marks = w.project.recipe.star_overrides[reference.coordinates.anchor]
        point = marks[0]['point']
        np.testing.assert_allclose(point, native[index], atol=.65)
        self.assertFalse(marks[0]['include'])
        self.assertEqual(w.epoch, epoch)
        self.assertEqual(len(w.viewport.stellar_markers), 1)
        w.undo_action.trigger()
        self.wait()
        self.assertEqual(w.project.recipe.star_overrides, {})
        w.redo_action.trigger()
        self.wait()
        self.assertEqual(w.project.recipe.star_overrides[reference.coordinates.anchor][0]['point'], point)
        saved = self.root/'Stars edited.nightscape'
        w.project.save(saved)
        w.open_project(saved)
        self.wait()
        self.assertEqual(w.project.recipe.star_overrides[reference.coordinates.anchor][0]['point'], point)
        self.assertEqual(w.project.recipe.values('Stars')['star_reduction'], .65)

    def test_print_proof_is_a_view_setting(self):
        w = self.window
        source = sorted((self.root/'inputs').glob('Night sky *.tif'))[0]
        w.import_paths([source])
        self.wait()
        icc = self.root/'proof.icc'
        icc.write_bytes(profile_bytes('srgb'))
        state = w.project.state()
        pixels = w.preview_source.rgb.copy()
        failures = []

        def accept():
            dialog = self.app.activeModalWidget()
            try:
                browse = next(item for item in dialog.findChildren(QPushButton) if item.text() == 'Browse…')
                browse.click()
                gamut = next(item for item in dialog.findChildren(QCheckBox) if 'magenta' in item.text())
                gamut.setChecked(True)
                dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
            except Exception as error:
                failures.append(str(error))
                dialog.reject()

        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(icc), '')):
            QTimer.singleShot(0, accept)
            w.proof_settings()
        self.wait()
        self.assertEqual(failures, [])
        self.assertTrue(w.proof_action.isChecked())
        self.assertTrue(w.print_proof.gamut)
        self.assertFalse(w.preview_stretch.isEnabled())
        self.assertIn('Proof', w.view_info.text())
        self.assertEqual(w.project.state(), state)
        np.testing.assert_array_equal(w.preview_source.rgb, pixels)
        w.refresh_display()
        self.assertIsNotNone(w.proof_future)
        w.proof_action.trigger()
        self.wait()
        self.assertTrue(w.preview_stretch.isEnabled())
        self.assertNotIn('Proof', w.view_info.text())
        w.settings.sync()
        reopened = Window()
        try:
            self.assertEqual(reopened.proof_path, icc)
            self.assertTrue(reopened.print_proof.gamut)
            self.assertFalse(reopened.proof_action.isChecked())
        finally:
            reopened.close()

    def test_batch_dialog_loads_setup_and_exports_queue(self):
        from nightscape.engine.batch import BatchSetup, save_batch_setup

        w = self.window
        sample = Path('fixtures/sample/Nightscape Example.nightscape').resolve()
        projects = [self.root/'First.nightscape', self.root/'Second.nightscape']
        for destination in projects:
            copytree(sample, destination)
        missing = self.root/'Unavailable.nightscape'
        destination = self.root/'Batch outputs'
        setup = self.root/'Queued.json'
        save_batch_setup(setup, BatchSetup((projects[0], missing, projects[1]), destination))
        dialog = BatchExportDialog(w)
        dialog.show()
        try:
            with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(setup), '')):
                dialog.open_button.click()
            self.assertEqual(dialog.table.rowCount(), 3)
            self.assertEqual(dialog.table.item(2, 1).text(), 'Second.tif')
            dialog.private.click()
            self.assertEqual(dialog.table.item(2, 1).text(), 'nightscape-003.tif')
            self.assertTrue(dialog.run_button.isEnabled())
            dialog.run_button.click()
            self.wait()
            self.assertEqual([dialog.table.item(i, 2).text() for i in range(3)], ['Exported', 'Failed', 'Exported'])
            self.assertIn('"private": true', (destination/'nightscape-003.tif.nightscape.json').read_text())
            self.assertTrue(dialog.run_button.isEnabled())
            self.assertIsNone(w.project.root)
        finally:
            dialog.close()

    def test_trail_review_keeps_saved_marks_on_the_decoded_source(self):
        w = self.window
        w.import_paths(sorted((self.root/'inputs').glob('Night sky *.tif')))
        self.wait()
        w.start_stack()
        self.wait()
        self.assertIsNotNone(w.masters.sky, w.statusBar().currentMessage())
        w.enter_stack()
        self.wait()
        frame = w.project.frames[3]
        w.table.setCurrentIndex(w.model.index(3, 1))
        self.wait()
        w.tool.setCurrentIndex(w.tool.findData('Keep transient'))
        self.wait()
        self.assertEqual(w.overlay_choice.currentData(), 'Trail review')
        self.assertIsNotNone(w.trail_data[1])
        row, x = 326//4, 260
        self.assertGreater(float(w.trail_data[1][row, x]), .5)
        w.brush_size.setValue(5)
        w.viewport.fit()
        click = w.viewport.client_point(x, row).toPoint()
        QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=click)
        self.wait()
        self.assertEqual(w.project.strokes[-1].label, 'trail-keep')
        self.assertEqual(w.project.strokes[-1].anchor, frame.id)
        self.assertEqual(w.trail_data[0][row, x], 1)
        self.assertGreater(float(w.trail_data[1][row, x]), .5)
        w.tool.setCurrentIndex(w.tool.findData('Erase trail marks'))
        self.wait()
        QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=click)
        self.wait()
        self.assertEqual(w.trail_data[0][row, x], 0)
        w.undo_action.trigger()
        self.wait()
        self.assertEqual(w.trail_data[0][row, x], 1)
        root = self.root/'Reviewed trails.nightscape'
        w.project.save(root)
        w.open_project(root)
        self.wait()
        w.table.setCurrentIndex(w.model.index(3, 1))
        self.wait()
        w.overlay_choice.setCurrentIndex(w.overlay_choice.findData('Trail review'))
        self.wait()
        self.assertEqual(w.trail_data[0][row, x], 1)


if __name__ == '__main__':
    unittest.main()
