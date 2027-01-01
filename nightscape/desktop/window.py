"""Native photographic workstation and job supervision."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np
from PyQt6.QtCore import QSettings, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                             QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                             QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTableView,
                             QListWidget, QListWidgetItem, QTabWidget, QTextEdit, QToolBar, QToolButton, QVBoxLayout, QWidget, QSlider)

from nightscape.cli import paths as expanded_paths
from nightscape.engine.batch import PHOTO_PRODUCTS, PRODUCTS
from nightscape.engine.color import PrintProof, convert, profile_description, proof_preview, read_profile
from nightscape.engine.core import Cancelled, Coordinates, Job, ProcessingError, Space
from nightscape.engine.io import SUPPORTED, export_image, load_image
from nightscape.engine.masks import make_selection, project_mask, trail_marks
from nightscape.engine.pipeline import (CALIBRATION_ROLES, GROUND_ROLES, SKY_ROLES, frame_lens, pin_branch, pinned_signature, process,
                                        processing_receipt, render)
from nightscape.engine.preview import PreviewPyramid
from nightscape.engine.project import Mode, Project, Recipe, Role, SCOPES, SETTINGS, Stroke, atomic_json, from_state, load_project
from .model import FrameModel
from nightscape.engine.transients import review_positive_residuals
from .view import Histogram, Viewport, display_image, overlay_image, trail_overlay

LABELS = {
    'exposure': 'Exposure (EV)', 'temperature': 'Temperature', 'tint': 'Tint', 'black': 'Black point',
    'white': 'White point', 'midpoint': 'Midpoint', 'contrast': 'Contrast', 'shadows': 'Shadows',
    'highlights': 'Highlights', 'saturation': 'Saturation', 'vibrance': 'Vibrance', 'curve': 'Midtone curve',
    'stretch': 'Asinh stretch', 'mtf': 'Astro midtones balance', 'texture': 'Texture',
    'protect_shadows': 'Protect deep shadows', 'protect_highlights': 'Protect bright highlights', 'clarity': 'Clarity', 'denoise': 'Denoise', 'sharpen': 'Sharpen',
    'vignette': 'Vignette', 'red_emission': 'Red nebula amount', 'red_threshold': 'Red excess threshold',
    'red_scale': 'Red excess scale (px)', 'ha_amount': 'Measured Ha amount', 'ha_continuum': 'Ha continuum multiplier',
    'ha_luminance': 'Ha luminance',
    'star_protection': 'Star core protection', 'glow': 'Glow strength', 'glow_radius': 'Glow radius (px)',
    'glow_threshold': 'Minimum star flux', 'glow_softness': 'Glow softness',
    'dehaze': 'Dehaze', 'hue': 'Hue (°)', 'chroma_denoise': 'Chroma denoise',
    'shadow_grade': 'Shadow color', 'highlight_grade': 'Highlight color', 'ca_red': 'Red radial correction',
    'ca_blue': 'Blue radial correction', 'red_noise': 'Red noise threshold (σ)',
    'ha_headroom': 'Ha highlight compression', 'glow_redistribution': 'Flux redistribution',
    'star_reduction': 'Size reduction', 'reduction_threshold': 'Minimum flux',
}
ICC_INTENTS = [('Relative colorimetric', 'relative'), ('Perceptual', 'perceptual'),
               ('Saturation', 'saturation'), ('Absolute colorimetric', 'absolute')]
PRIMARY = ('exposure', 'temperature', 'tint', 'contrast', 'shadows', 'highlights', 'saturation')
SECONDARY = ('black', 'white', 'midpoint', 'curve', 'protect_shadows', 'protect_highlights', 'mtf', 'stretch',
             'vibrance', 'texture', 'clarity', 'denoise', 'sharpen', 'vignette')
SKY = ('red_emission', 'red_threshold', 'red_scale', 'red_noise',
       'ha_amount', 'ha_continuum', 'ha_luminance', 'ha_headroom')
STARS = ('glow', 'glow_radius', 'glow_threshold', 'glow_softness', 'glow_redistribution')
STAR_REDUCTION = ('star_reduction', 'reduction_threshold')
STAR_PICK_TOOLS = ('Include star', 'Exclude star', 'Reset star')
RED_SAMPLE_TOOL = 'RGB continuum sample'
PRODUCT_LABELS = {'red-emission': 'Red nebula mask'}
TRAIL_TOOLS = {'Keep transient': 'trail-keep', 'Reject trail': 'trail-reject', 'Erase trail marks': 'trail-erase'}
COLOR = ('hue', 'shadow_grade', 'highlight_grade', 'dehaze', 'chroma_denoise', 'ca_red', 'ca_blue')
TOOLTIPS = {
    'exposure': 'Multiply scene-linear RGB by two per stop. Adjusting this does not restack the frames.',
    'temperature': 'Relative warm/cool correction in working RGB. Values are relative rather than Kelvin.',
    'tint': 'Relative green/magenta correction in working RGB.',
    'curve': 'Lift or lower the midpoint using a shape-preserving curve.',
    'red_emission': 'Enhance recorded broadband red excess. RGB data cannot isolate or measure the H-alpha line.',
    'ha_amount': 'Mix measured narrowband signal after registration and continuum fitting. Requires a genuine Ha source.',
    'ha_continuum': 'Adjust the measured continuum subtraction around the fitted sky background. Review the signed Ha signal.',
    'glow': 'Add halos using measured stellar signal inside valid sky coverage.',
    'glow_redistribution': 'At zero the halo is additive. At one it redistributes measured flux with conserved channel totals.',
    'star_reduction': 'Contract measured profiles of isolated, unsaturated stars. The surrounding sky stays intact.',
    'reduction_threshold': 'Minimum measured star flux for size reduction. Included stars can bypass this threshold.',
}


def theme(app, dark=True):
    app.setStyle('Fusion')
    palette = QPalette()
    colors = {'Window': '#24272a', 'WindowText': '#e0e2e4', 'Base': '#1b1d1f', 'AlternateBase': '#25282b',
              'ToolTipBase': '#303439', 'ToolTipText': '#eff1f2', 'Text': '#e1e2e4', 'Button': '#2c3034',
              'ButtonText': '#e0e2e4', 'BrightText': '#fff', 'Highlight': '#d9a66b', 'HighlightedText': '#17191b',
              'Mid': '#404347', 'Dark': '#181a1c', 'Link': '#8db8e5', 'PlaceholderText': '#9ba3aa'}
    if dark:
        for role, value in colors.items():
            palette.setColor(getattr(QPalette.ColorRole, role), QColor(value))
        for role in ('Text', 'ButtonText', 'WindowText'):
            palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), QColor('#90969d'))
    app.setPalette(palette)
    app.setStyleSheet("""
        QMainWindow::separator {width: 1px; height: 1px; background: palette(mid);}
        QToolBar {spacing: 7px; padding: 5px 8px; border: none; border-bottom: 1px solid palette(mid);}
        QDockWidget::title {padding: 7px 9px; border-bottom: 1px solid palette(mid); text-align: left;}
        QToolButton#stage {padding: 5px 13px; border: 1px solid transparent; border-radius: 2px;}
        QToolButton#stage:hover {background: palette(button);}
        QToolButton#stage:checked {color: palette(highlight); border-color: palette(mid); background: palette(base);}
        QPushButton#accent {background: palette(highlight); color: palette(highlighted-text); padding: 5px 11px; border: 1px solid palette(highlight); border-radius: 2px;}
        QPushButton#accent:disabled {background: palette(button); color: palette(button-text); border-color: palette(mid);}
        QFrame#viewBar {border-bottom: 1px solid palette(mid);}
        QFrame#viewFooter {border-top: 1px solid palette(mid);}
        QTableView {border: 1px solid palette(mid); gridline-color: palette(mid);}
        QHeaderView::section {padding: 4px 5px; border: 0; border-bottom: 1px solid palette(mid); background: palette(button);}
        QTabWidget::pane {border: 1px solid palette(mid);}
        QToolButton#section {text-align: left; padding: 6px 0px; border: none; border-top: 1px solid palette(mid); font-weight: bold;}
    """)


def combo(items, callback=None):
    control = QComboBox()
    for item in items:
        if isinstance(item, tuple):
            control.addItem(*item)
        else:
            control.addItem(str(item), item)
    if callback:
        control.currentIndexChanged.connect(lambda _: callback(control.currentData()))
    control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    control.setMinimumContentsLength(8)
    return control


def form():
    layout = QFormLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setVerticalSpacing(7)
    layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return layout


def button(text, callback, accent=False):
    control = QPushButton(text)
    if accent:
        control.setObjectName('accent')
    control.clicked.connect(callback)
    return control


def heading(text):
    label = QLabel(text)
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    return label


def number(minimum, maximum, step, callback):
    control = QDoubleSpinBox()
    control.setDecimals(3 if step < .01 else 2)
    control.setRange(minimum, maximum)
    control.setSingleStep(step)
    control.setKeyboardTracking(False)
    control.valueChanged.connect(callback)
    return control


def dialog_buttons(dialog):
    choices = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    choices.accepted.connect(dialog.accept)
    choices.rejected.connect(dialog.reject)
    return choices


class Adjustment(QWidget):
    def __init__(self, key, callback):
        super().__init__()
        minimum, maximum, default = SETTINGS[key]
        self.factor = 10000 if key.startswith('ca_') else 100 if maximum <= 16 else 10
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(5)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(round(minimum*self.factor), round(maximum*self.factor))
        self.slider.setAccessibleName(LABELS[key] + ' slider')
        step = .001 if key.startswith('ca_') else .1 if maximum > 16 else .05
        self.spin = number(minimum, maximum, step, lambda value: self.numeric(value, key, callback))
        self.spin.setAccessibleName(LABELS[key] + ' value')
        self.spin.setFixedWidth(65)
        self.slider.valueChanged.connect(lambda value: self.spin.setValue(value/self.factor))
        reset = QToolButton(text='↺')
        reset.setToolTip('Reset ' + LABELS[key])
        reset.setAccessibleName('Reset ' + LABELS[key])
        reset.clicked.connect(lambda: self.spin.setValue(default))
        line.addWidget(self.slider, 1)
        line.addWidget(self.spin)
        line.addWidget(reset)
        self.setToolTip(TOOLTIPS.get(key, LABELS[key]))

    def numeric(self, value, key, callback):
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(value*self.factor))
        callback(key, value)

    def set_value(self, value):
        with QSignalBlocker(self.spin), QSignalBlocker(self.slider):
            self.spin.setValue(value)
            self.slider.setValue(round(value*self.factor))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.masters = self.displayed = self.before = self.preview_source = self.selection = None
        self.trail_data = None
        self.pyramid = self.layout_shape = None
        self.full_preview = False
        self.active_id = ''
        self.view_source = True
        self.active_stage = 'Import'
        self.product = 'composite'
        self.scope = 'Global'
        self.monitor_profile = None
        self.print_proof = None
        self.proof_path = None
        self.proof_label = ''
        self.match_brightness = False
        self.thumbnails = {}
        self.undo_stack, self.redo_stack = [], []
        self.history_link = None
        self.epoch, self.result_epoch, self.edit_revision = 0, -1, 0
        self.pending_preview = self.pending_render = False
        self.future = self.job = self.callback = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nightscape')
        self.proof_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nightscape-proof')
        self.proof_future = self.pending_proof = None
        self.display_generation = 0
        self.messages = SimpleQueue()
        self.settings = QSettings('Nightscape', 'Nightscape')
        self.stage_buttons, self.recipe_controls, self.adjustments = {}, {}, {}
        self.setWindowTitle('Nightscape')
        self.resize(1366, 768)
        self.setMinimumSize(1050, 640)
        self.setDockNestingEnabled(False)
        self.setAnimated(False)
        self.make_menu()
        self.make_workflow()
        self.make_view()
        self.make_frames()
        self.make_inspector()
        self.make_status()
        self.restore_proof()
        self.resizeDocks([self.frames_dock, self.inspector], [310, 300], Qt.Orientation.Horizontal)
        if self.settings.contains('window/geometry'):
            self.restoreGeometry(self.settings.value('window/geometry'))
        if self.settings.contains('window/docks'):
            self.restoreState(self.settings.value('window/docks'))
        self.poll_timer = QTimer(self, interval=65)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start()
        self.render_timer = QTimer(self, singleShot=True, interval=90)
        self.render_timer.timeout.connect(self.request_render)
        self.save_timer = QTimer(self, singleShot=True, interval=700)
        self.save_timer.timeout.connect(self.autosave)
        for sequence, callback in [('B', self.brush_shortcut), ('0', self.viewport.fit), ('1', self.viewport.actual),
                                   ('V', self.compare.toggle)]:
            shortcut = QShortcut(QKeySequence(sequence), self.viewport)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(callback)
        self.refresh()

    def action(self, menu, text, callback, shortcut=None):
        action = QAction(text, self)
        action.triggered.connect(callback)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        menu.addAction(action)
        return action

    def make_menu(self):
        file = self.menuBar().addMenu('&File')
        self.action(file, '&New project', self.new_project, 'Ctrl+N')
        self.action(file, '&Open project…', self.open_dialog, 'Ctrl+O')
        self.action(file, '&Import photos…', self.import_dialog, 'Ctrl+I')
        self.action(file, 'Import a folder…', self.import_folder)
        file.addSeparator()
        self.action(file, '&Save project', self.save_project, 'Ctrl+S')
        self.action(file, 'Save project as…', lambda: self.save_project(force=True), 'Ctrl+Shift+S')
        self.action(file, 'Save portable copy…', lambda: self.save_project(force=True, portable=True))
        self.action(file, 'Export image…', self.export_dialog, 'Ctrl+E')
        self.action(file, 'Batch export…', self.batch_export_dialog)
        file.addSeparator()
        self.action(file, 'Quit', self.close, 'Ctrl+Q')
        edit = self.menuBar().addMenu('&Edit')
        self.undo_action = self.action(edit, 'Undo', self.undo, 'Ctrl+Z')
        self.redo_action = self.action(edit, 'Redo', self.redo, 'Ctrl+Shift+Z')
        self.action(edit, 'Save snapshot…', self.save_snapshot)
        self.action(edit, 'Restore snapshot…', self.restore_snapshot)
        self.action(edit, 'Capture notes…', self.capture_notes)
        self.action(edit, 'Save scoped preset…', self.save_preset)
        self.action(edit, 'Apply scoped preset…', self.open_preset)
        self.view_menu = self.menuBar().addMenu('&View')
        light = self.action(self.view_menu, 'Light appearance', self.toggle_theme)
        light.setCheckable(True)
        light.setChecked(self.settings.value('appearance/light', False, type=bool))
        self.action(self.view_menu, 'Select monitor ICC profile…', self.select_monitor)
        self.action(self.view_menu, 'Use sRGB monitor preview', self.reset_monitor)
        self.action(self.view_menu, 'Print proof settings…', self.proof_settings)
        self.proof_action = self.action(self.view_menu, 'Print soft proof', self.toggle_proof)
        self.proof_action.setCheckable(True)
        self.proof_action.setEnabled(False)
        clip = self.action(self.view_menu, 'Highlight output clipping', self.toggle_clipping)
        clip.setCheckable(True)
        match = self.action(self.view_menu, 'Match comparison brightness', self.toggle_comparison_brightness)
        match.setCheckable(True)
        self.clip_preview = False
        tools = self.menuBar().addMenu('&Tools')
        self.action(tools, 'Stack project', self.start_stack, 'Ctrl+Return')
        self.action(tools, 'Keep sky result', lambda: self.keep('sky'))
        self.action(tools, 'Keep foreground result', lambda: self.keep('ground'))
        self.action(tools, 'Release kept sky', lambda: self.release('sky'))
        self.action(tools, 'Release kept foreground', lambda: self.release('ground'))
        self.action(tools, 'Processing report…', self.show_report)
        self.action(tools, 'Review import grouping…', self.suggest_groups)
        self.action(tools, 'Import anchored PNG sky mask…', self.import_mask)
        self.action(tools, 'Remove imported sky mask', self.remove_imported_mask)
        self.action(tools, 'Set terrain control points…', self.terrain_controls)
        tools.addSeparator()
        self.action(tools, 'Solve with Astrometry.net…', self.solve_dialog)
        self.action(tools, 'Solve from a regional catalog…', self.solve_catalog_dialog)
        self.action(tools, 'Photometric color calibration…', self.photometry_dialog)
        self.action(tools, 'Clear solved WCS and photometry', self.clear_solution)
        self.action(tools, 'External sky processing…', self.external_dialog)
        self.action(tools, 'External sky opacity…', self.external_opacity)
        self.action(tools, 'Clear external sky result', self.clear_external)
        tools.addSeparator()
        self.action(tools, 'Assemble panorama…', self.mosaic_dialog)
        self.action(tools, 'Open PTO in Hugin…', self.hugin_dialog)
        help_menu = self.menuBar().addMenu('&Help')
        self.action(help_menu, 'Workflow and shortcuts', self.show_help)
        self.action(help_menu, 'Installed tool capabilities…', self.show_diagnostics)

    def make_workflow(self):
        bar = QToolBar('Workflow', objectName='workflow')
        bar.setMovable(False)
        self.addToolBar(bar)
        for label, handler in [('Import', self.import_dialog), ('Stack', self.enter_stack),
                               ('Edit', self.enter_edit), ('Export', self.export_dialog)]:
            widget = QToolButton(text=label, objectName='stage', checkable=True)
            widget.clicked.connect(handler)
            bar.addWidget(widget)
            self.stage_buttons[label] = widget
        stretch = QWidget()
        stretch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(stretch)
        self.project_label = QLabel('Untitled project')
        bar.addWidget(self.project_label)

    def make_view(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        top = QFrame(objectName='viewBar')
        row = QHBoxLayout(top)
        row.setContentsMargins(9, 5, 9, 5)
        row.setSpacing(7)
        products = [(PRODUCT_LABELS.get(name, name.replace('-', ' ').capitalize()), name) for name in PRODUCTS]
        self.product_choice = combo([('Source', 'source'), *products], self.choose_product)
        self.product_choice.setMinimumContentsLength(15)
        self.product_choice.setAccessibleName('Viewport product')
        row.addWidget(self.product_choice)
        row.addWidget(button('Fit', lambda: self.viewport.fit()))
        row.addWidget(button('100%', lambda: self.viewport.actual()))
        self.compare = QCheckBox('Before / after')
        self.compare.toggled.connect(self.compare_changed)
        row.addWidget(self.compare)
        row.addStretch()
        self.viewport_label = QLabel('No image')
        row.addWidget(self.viewport_label)
        layout.addWidget(top)
        self.viewport = Viewport()
        self.viewport.files_dropped.connect(lambda names: self.import_paths([Path(name) for name in names]))
        self.viewport.stroke.connect(self.stroke)
        self.viewport.picked.connect(self.pick_sample)
        self.viewport.scale_changed.connect(lambda text: self.scale_label.setText(text))
        self.viewport.full_resolution_requested.connect(self.request_full_preview)
        layout.addWidget(self.viewport, 1)
        bottom = QFrame(objectName='viewFooter')
        row = QHBoxLayout(bottom)
        row.setContentsMargins(9, 5, 9, 5)
        self.view_info = QLabel('Import a photo sequence to review its sky and foreground.')
        self.view_info.setTextFormat(Qt.TextFormat.PlainText)
        self.view_info.setWordWrap(True)
        row.addWidget(self.view_info, 1)
        self.scale_label = QLabel('Fit')
        row.addWidget(self.scale_label)
        layout.addWidget(bottom)
        self.setCentralWidget(central)

    def make_frames(self):
        self.frames_dock = QDockWidget('Frames', self, objectName='frames')
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        bar.addWidget(button('Add photos…', self.import_dialog))
        bar.addWidget(button('Folder…', self.import_folder))
        layout.addLayout(bar)
        self.model = FrameModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setShowGrid(False)
        from PyQt6.QtCore import QSize
        self.table.setIconSize(QSize(27, 18))
        self.table.setAccessibleName('Imported frames. S marks the sky reference and F marks the foreground reference.')
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column, width in ((0, 34), (2, 91), (3, 51)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, width)
        self.table.selectionModel().currentRowChanged.connect(self.selected)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.frame_menu)
        layout.addWidget(self.table, 1)
        roles = form()
        self.role_choice = combo(list(Role), self.change_role)
        roles.addRow('Role', self.role_choice)
        layout.addLayout(roles)
        ref = QHBoxLayout()
        ref.addWidget(button('Sky ref.', lambda: self.set_reference('sky')))
        ref.addWidget(button('Foreground ref.', lambda: self.set_reference('ground')))
        layout.addLayout(ref)
        self.frame_summary = QLabel('No frames imported', wordWrap=True)
        layout.addWidget(self.frame_summary)
        self.frames_dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.frames_dock)
        self.view_menu.addAction(self.frames_dock.toggleViewAction())

    def make_inspector(self):
        self.inspector = QDockWidget('Adjustments', self, objectName='inspector')
        outer = QWidget()
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(8, 8, 8, 8)
        self.scope_tabs = QTabWidget()
        self.scope_tabs.setAccessibleName('Adjustment scope')
        for scope in SCOPES:
            self.scope_tabs.addTab(QWidget(), scope)
        self.scope_tabs.setFixedHeight(self.scope_tabs.tabBar().sizeHint().height()+3)
        self.scope_tabs.currentChanged.connect(self.change_scope)
        layout.addWidget(self.scope_tabs)
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages = QTabWidget(documentMode=True)
        self.pages.setAccessibleName('Stack setup and editor')
        self.stack_page = self.build_stack()
        self.editor_page = self.build_editor()
        self.pages.addTab(self.stack_page, 'Stack setup')
        self.pages.addTab(self.editor_page, 'Editor')
        self.scroll.setWidget(self.pages)
        layout.addWidget(self.scroll, 1)
        self.inspector.setWidget(outer)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector)
        self.view_menu.addAction(self.inspector.toggleViewAction())

    def section(self, layout, title, open_=False):
        toggle = QToolButton(text=title, checkable=True, checked=open_, objectName='section')
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)
        content = QWidget()
        content.setVisible(open_)
        toggle.toggled.connect(content.setVisible)
        toggle.toggled.connect(lambda visible: toggle.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow))
        layout.addWidget(toggle)
        layout.addWidget(content)
        return content

    def recipe_field(self, layout, label, key, options=None, bounds=None, tip='', *, span=False):
        callback = lambda value: self.set_recipe(key, value, label)
        if options:
            widget = combo(options, callback)
        elif bounds:
            widget = number(*bounds, callback)
        else:
            widget = QCheckBox()
            widget.toggled.connect(callback)
        widget.setAccessibleName(label)
        widget.setToolTip(tip)
        if span:
            widget.setText(label)
            layout.addRow(widget)
        else:
            layout.addRow(label, widget)
        self.recipe_controls[key] = widget
        return widget

    def build_stack(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(7, 6, 7, 5)
        layout.setSpacing(8)
        fields = form()
        layout.addWidget(heading('References and integration'))
        self.recipe_field(fields, 'Alignment mode', 'mode', list(Mode), tip='Freeze foreground uses the terrain reference canvas. Freeze sky uses the celestial reference canvas. Each aligns both branches independently.')
        self.recipe_field(fields, 'Integration', 'method', ['Robust mean', 'Mean', 'Median'], tip='Robust mean rejects outliers where five or more samples cover a pixel.')
        self.recipe_field(fields, 'Foreground', 'foreground', ['Average', 'Focus', 'HDR', 'Exposure fusion', 'Focus + HDR'], tip='Assign focus position IDs or exposure times through frame metadata.')
        layout.addLayout(fields)
        self.stack_button = button('Stack frames', self.start_stack, True)
        layout.addWidget(self.stack_button)
        mask = self.section(layout, 'Sky selection', True)
        masks = form()
        mask.setLayout(masks)
        self.recipe_field(masks, 'Automatic skyline', 'automatic_mask', tip='Image-based skyline proposal. Review foliage and ambiguous terrain, then paint corrections.')
        self.overlay_choice = combo(['Off', 'Sky selection', 'Blend alpha', 'Uncertain edge', 'Trail review'], self.change_overlay)
        masks.addRow('Overlay', self.overlay_choice)
        self.tool = combo(['Pan', 'Sky brush', 'Foreground brush', 'Erase correction', 'Sky polygon', 'Foreground polygon',
                           *TRAIL_TOOLS, 'Focus source', 'Motion protection', 'Gradient sample'], self.tool_changed)
        masks.addRow('Tool', self.tool)
        self.brush_size = QSpinBox(minimum=1, maximum=2000, value=22, suffix=' px')
        self.brush_size.valueChanged.connect(lambda size: setattr(self.viewport, 'radius', float(size)))
        masks.addRow('Brush radius', self.brush_size)
        self.overlay_opacity = number(0., 1., .05, lambda _: self.update_overlay())
        with QSignalBlocker(self.overlay_opacity):
            self.overlay_opacity.setValue(.30)
        masks.addRow('Overlay opacity', self.overlay_opacity)
        self.recipe_field(masks, 'Feather (px)', 'feather', bounds=(0., 64., .5))
        self.recipe_field(masks, 'Edge shift (px)', 'edge_shift', bounds=(-64., 64., .5))
        self.recipe_field(masks, 'Measure edge opacity', 'matte_edges',
                          tip='Measure fractional coverage on unshifted linear edges. Feather above zero sets the estimation radius.')
        self.recipe_field(masks, 'Invert', 'invert_mask')
        geometry = self.section(layout, 'Registration and resources')
        registration = form()
        self.registration_fields = registration
        geometry.setLayout(registration)
        self.recipe_field(registration, 'Sky registration', 'sky_alignment', ['Stars', 'Camera rotation', 'Fixed'])
        self.recipe_field(registration, 'Terrain registration', 'ground_alignment', ['Tripod', 'Features'])
        self.recipe_field(registration, 'Stellar normalization', 'normalize_sky',
                          tip='Match exposure using isolated stars and subtract their local background for the measurement.')
        self.recipe_field(registration, 'Allow mixed sky response', 'allow_mixed_sky_response',
                          tip='Include reviewed camera, filter or input-domain differences. Color response may vary.', span=True)
        self.recipe_field(registration, 'Use reference ground session', 'ground_session_only',
                          tip='Keep terrain from the foreground reference session. Sky captures can come from other sessions.', span=True)
        self.recipe_field(registration, 'Sky window (min)', 'sky_minutes', bounds=(0., 1440., 1.), tip='Use captures near the celestial reference time. Zero includes all capture times.')
        self.recipe_field(registration, 'Sky reference only', 'sky_reference_only', tip='Use one real capture for moving aurora or clouds while still averaging the foreground.')
        self.recipe_field(registration, 'Lens projection', 'lens_projection', ['Rectilinear', 'Equidistant'])
        self.recipe_field(registration, 'Focal length (px)', 'focal_pixels', bounds=(0., 100000., 10.))
        self.recipe_field(registration, 'Radial coefficient k1', 'lens_k1', bounds=(-.25, .25, .001))
        self.recipe_field(registration, 'Radial coefficient k2', 'lens_k2', bounds=(-.2, .2, .001))
        self.lens_profile_status = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.lens_profile_status.setAccessibleName('Lens profile')
        registration.addRow(self.lens_profile_status)
        lens_buttons = QHBoxLayout()
        lens_buttons.addWidget(button('Load profile…', self.open_lens_profile))
        self.fit_lens_button = button('Fit profile…', self.fit_lens_dialog)
        lens_buttons.addWidget(self.fit_lens_button)
        registration.addRow(lens_buttons)
        lens_actions = QHBoxLayout()
        self.export_lens_button = button('Export profile…', self.export_lens_profile)
        self.clear_lens_button = button('Clear profile', lambda: self.set_lens_profile(None))
        lens_actions.addWidget(self.export_lens_button)
        lens_actions.addWidget(self.clear_lens_button)
        registration.addRow(lens_actions)
        self.recipe_field(registration, 'Memory ceiling (MiB)', 'memory_mib', bounds=(32., 65536., 64.))
        self.stack_note = QLabel('Review the estimated skyline before stacking.', wordWrap=True)
        layout.addWidget(self.stack_note)
        layout.addStretch(1)
        return page

    def add_adjustments(self, layout, keys):
        for key in keys:
            control, label = Adjustment(key, self.set_adjustment), QLabel(LABELS[key])
            label.setBuddy(control.spin)
            layout.addRow(label, control)
            self.adjustments[key] = control, label

    def build_editor(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(7, 7, 7, 5)
        layout.setSpacing(7)
        header = QHBoxLayout()
        self.editor_heading = heading('Global adjustments')
        header.addWidget(self.editor_heading, 1)
        self.lock = QCheckBox('Lock')
        self.lock.setToolTip('Prevent changes to the selected sky or foreground edit scope.')
        self.lock.toggled.connect(self.set_lock)
        header.addWidget(self.lock)
        layout.addLayout(header)
        body = form()
        self.add_adjustments(body, PRIMARY)
        layout.addLayout(body)
        self.star_panel = QWidget()
        star_layout = QVBoxLayout(self.star_panel)
        star_layout.setContentsMargins(0, 0, 0, 0)
        stellar_controls = form()
        self.section(star_layout, 'Star size reduction', True).setLayout(stellar_controls)
        self.add_adjustments(stellar_controls, STAR_REDUCTION)
        selection = QHBoxLayout()
        self.star_select_buttons = []
        for label_text, mode in zip(('Include…', 'Exclude…', 'Reset…'), STAR_PICK_TOOLS):
            control = button(label_text, lambda _, selected=mode: self.start_star_pick(selected))
            control.setAccessibleName(mode)
            selection.addWidget(control)
            self.star_select_buttons.append(control)
        stellar_controls.addRow(selection)
        self.clear_stars = button('Clear star marks', self.clear_star_marks)
        self.clear_stars.setToolTip('Clear includes and excludes for the current sky reference.')
        stellar_controls.addRow(self.clear_stars)
        layout.addWidget(self.star_panel)
        details = self.section(layout, 'Levels, curves and detail')
        settings = form()
        details.setLayout(settings)
        self.add_adjustments(settings, SECONDARY)
        settings.addRow(button('Edit point curve…', self.curve_dialog))
        settings.addRow(button('Individual channel levels…', self.channel_levels))
        settings.addRow(button('Reorder edit operations…', self.edit_order_dialog))
        self.horizon_strength = self.recipe_field(
            settings, 'Match horizon color', 'horizon_match', bounds=(0., 1., .05),
            tip='Match replacement terrain near the horizon to the same terrain photographed in the sky reference.')
        self.horizon_label = settings.labelForField(self.horizon_strength)
        color = self.section(layout, 'Color and local masks')
        color_rows = form()
        color.setLayout(color_rows)
        self.add_adjustments(color_rows, COLOR)
        color_rows.addRow(button('Neutral white balance sample', self.start_neutral_sample))
        color_rows.addRow(button('Channel mixer…', self.channel_mixer))
        color_rows.addRow(button('HSL color mixer…', self.hsl_dialog))
        color_rows.addRow(button('Add local edit mask…', self.local_mask_dialog))
        color_rows.addRow(button('Paint local edit mask', lambda: self.start_edit_brush(False)))
        color_rows.addRow(button('Erase local edit mask', lambda: self.start_edit_brush(True)))
        color_rows.addRow(button('Clear local edit masks', self.clear_local_masks))
        self.astro_panel = self.section(layout, 'Astronomical finishing')
        astro = form()
        self.astro_panel.setLayout(astro)
        self.add_adjustments(astro, SKY + STARS + ('star_protection',))
        self.red_mask_button = button('Preview red nebula mask', lambda: self.choose_product('red-emission'))
        self.red_pick_button = button('Sample RGB continuum', self.start_red_sampling)
        self.red_clear_button = button('Use automatic continuum', self.clear_red_samples)
        for control in (self.red_mask_button, self.red_pick_button, self.red_clear_button):
            astro.addRow(control)
        self.glow_preset = combo(['Custom', 'Natural', 'Soft diffusion'], self.set_glow_preset)
        astro.addRow('Glow preset', self.glow_preset)
        self.preset_label = astro.labelForField(self.glow_preset)
        self.clear_gradients = button('Clear gradient samples', self.clear_gradient_samples)
        astro.addRow(self.clear_gradients)
        geometry = self.section(layout, 'Crop, rotation and output')
        geom = form()
        geometry.setLayout(geom)
        geom.addRow('Crop', button('Set bounds…', self.crop_dialog))
        self.recipe_field(geom, 'Rotation (°)', 'rotation', bounds=(-180., 180., .1))
        self.recipe_field(geom, 'Resize width (px)', 'resize_width', bounds=(0., 25000., 10.))
        self.preview_stretch = number(0., 50., .5, lambda _: self.refresh_display())
        geom.addRow('Screen stretch', self.preview_stretch)
        self.preview_stretch.setToolTip('Display-only stretch. Exports and measurements use unchanged pixels.')
        layout.addWidget(button('Reset this scope', self.reset_scope))
        layout.addStretch(1)
        return page

    def make_status(self):
        self.progress = QProgressBar(minimum=0, maximum=100, value=0)
        self.progress.setFixedWidth(120)
        self.progress.hide()
        self.cancel_button = button('Cancel', self.cancel)
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_button)
        self.statusBar().showMessage('Ready')

    def set_stage(self, stage):
        self.active_stage = stage
        for name, widget in self.stage_buttons.items():
            widget.setChecked(name == stage)

    def enter_stack(self):
        self.set_stage('Stack')
        self.pages.setCurrentWidget(self.stack_page)
        self.choose_product('source')
        self.set_combo(self.overlay_choice, 'Sky selection')
        self.update_overlay()

    def enter_edit(self):
        self.set_stage('Edit')
        self.pages.setCurrentWidget(self.editor_page)
        if self.masters:
            self.choose_product('composite')
        else:
            self.statusBar().showMessage('Stack the selected sources to edit a result.')

    @staticmethod
    def set_combo(widget, value):
        index = widget.findData(value)
        if index >= 0:
            with QSignalBlocker(widget):
                widget.setCurrentIndex(index)

    def current_frame(self):
        return self.project.lookup(self.active_id)

    def refresh(self, model=True):
        if model:
            with QSignalBlocker(self.table.selectionModel()):
                self.model.refresh()
                index = next((i for i, frame in enumerate(self.project.frames) if frame.id == self.active_id), -1)
                if index >= 0:
                    self.table.selectRow(index)
                    self.table.setCurrentIndex(self.model.index(index, 1))
        self.project_label.setText(self.project.root.stem if self.project.root else 'Untitled project')
        self.setWindowTitle('Nightscape' + (' · ' + self.project.root.stem if self.project.root else ''))
        frame = self.current_frame()
        self.role_choice.setEnabled(frame is not None)
        if frame:
            self.set_combo(self.role_choice, frame.role)
            name = self.frame_name(frame)
            summary = self.masters.report.get('quality', {}).get(frame.id, {}) if self.masters else {}
            sessions = self.masters.report.get('capture_sessions', {}).get('sources', {}) if self.masters else {}
            session = frame.session or sessions.get(frame.id, {}).get('name', '')
            if session and session != 'Unassigned':
                name = f'{name} · {session}'
            review = ', '.join(summary.get('review', []))
            self.frame_summary.setText(f'{sum(item.included for item in self.project.frames)} included · {name}' + ('\n' + review if review else ''))
        else:
            self.frame_summary.setText(f'{len(self.project.frames)} frames imported' if self.project.frames else 'No frames imported')
        for key, control in self.recipe_controls.items():
            value = getattr(self.project.recipe, key)
            if isinstance(control, QComboBox):
                self.set_combo(control, value)
            else:
                with QSignalBlocker(control):
                    if isinstance(control, QCheckBox):
                        control.setChecked(value)
                    else:
                        control.setValue(value)
        profile = self.project.recipe.lens_profile
        for key in ('lens_projection', 'focal_pixels', 'lens_k1', 'lens_k2'):
            control = self.recipe_controls[key]
            control.setEnabled(not profile)
            control.setVisible(not profile)
            self.registration_fields.labelForField(control).setVisible(not profile)
        description = 'Manual lens settings'
        if profile:
            rms = profile['measurement']['validation_rms_px']
            description = (f"{profile['name']} · {rms:.2f} px held-out RMS\n"
                           f"{profile['projection']} · k1 {profile['k1']:.4f} · k2 {profile['k2']:.4f}")
        self.lens_profile_status.setText(description)
        self.lens_profile_status.setToolTip(description)
        self.lens_profile_status.setMinimumHeight(self.lens_profile_status.fontMetrics().lineSpacing() * (3 if profile else 1))
        self.fit_lens_button.setEnabled(frame is not None and self.future is None)
        self.export_lens_button.setEnabled(bool(profile))
        self.clear_lens_button.setEnabled(bool(profile))
        self.stack_button.setEnabled(bool(self.project.frames) and self.future is None)
        self.refresh_products()
        self.refresh_scope()
        self.undo_action.setEnabled(bool(self.undo_stack))
        self.redo_action.setEnabled(bool(self.redo_stack))
        self.set_stage(self.active_stage)

    def refresh_products(self):
        available = {'source'}
        masters = self.masters
        if masters:
            available.add('composite')
            if masters.selection:
                available.add('mask')
            if masters.sky:
                available.update(('sky', 'stars', 'coverage', 'effective', 'rejection', 'red-emission'))
            if masters.ground:
                available.update(('foreground', 'foreground-coverage'))
            if masters.sky and masters.ground:
                available.update(('edge-difference', 'horizon-gaps'))
            if masters.focus_sources is not None:
                available.update(('focus-sources', 'motion'))
            if masters.ha is not None:
                available.add('ha-signal')
            if self.project.recipe.external_sky:
                available.add('external-residual')
                if self.project.recipe.external_sky.get('background_asset'):
                    available.add('external-background')
        model = self.product_choice.model()
        for index in range(self.product_choice.count()):
            item = model.item(index)
            value = self.product_choice.itemData(index)
            item.setEnabled(value in available)
            item.setToolTip('' if value in available else 'This product is unavailable for the current stack.')

    def refresh_scope(self):
        self.editor_heading.setText(self.scope + ' adjustments')
        locked = self.scope in self.project.recipe.locked
        self.lock.setVisible(self.scope in ('Sky', 'Foreground'))
        self.clear_gradients.setVisible(self.scope == 'Sky')
        self.horizon_strength.setVisible(self.scope == 'Foreground')
        self.horizon_label.setVisible(self.scope == 'Foreground')
        self.horizon_strength.setEnabled(bool(self.masters and self.masters.horizon) and not locked)
        if not self.masters or not self.masters.horizon:
            self.horizon_strength.setToolTip('Requires corresponding terrain near the horizon in an untracked sky reference.')
        else:
            self.horizon_strength.setToolTip('Match only the terrain transition band toward the measured reference exposure and color.')
        self.glow_preset.setVisible(self.scope == 'Stars')
        self.preset_label.setVisible(self.scope == 'Stars')
        self.star_panel.setVisible(self.scope == 'Stars')
        anchor = self.masters.sky.image.coordinates.anchor if self.masters and self.masters.sky else ''
        ready = bool(anchor) and self.result_epoch == self.epoch
        for control in (self.red_mask_button, self.red_pick_button, self.red_clear_button):
            control.setVisible(self.scope == 'Sky')
        self.red_mask_button.setEnabled(ready)
        self.red_pick_button.setEnabled(ready and not locked)
        self.red_clear_button.setEnabled(bool(self.project.recipe.red_samples.get(anchor)) and not locked)
        for control in self.star_select_buttons:
            control.setEnabled(bool(anchor) and not locked)
        self.clear_stars.setEnabled(bool(self.project.recipe.star_overrides.get(anchor)) and not locked)
        with QSignalBlocker(self.lock):
            self.lock.setChecked(locked)
        values = self.project.recipe.values(self.scope)
        for key, (control, label) in self.adjustments.items():
            show = (key in PRIMARY + SECONDARY + COLOR or
                    self.scope == 'Sky' and key in SKY + ('star_protection',) or
                    self.scope == 'Stars' and key in STARS + STAR_REDUCTION + ('star_protection',))
            control.setVisible(show)
            label.setVisible(show)
            control.set_value(values[key])
            control.setEnabled(not locked)
        self.clear_gradients.setEnabled(not locked)

    def change_scope(self, index):
        if index >= 0:
            self.scope = SCOPES[index]
            if self.scope != 'Stars' and self.viewport.mode in STAR_PICK_TOOLS:
                self.viewport.set_mode('Pan')
            if self.scope != 'Sky' and self.viewport.mode == RED_SAMPLE_TOOL:
                self.viewport.set_mode('Pan')
            self.refresh_scope()

    def record(self, label, group=None):
        if group != self.history_link or group is None:
            self.undo_stack.append((label, deepcopy(self.project.state())))
            self.undo_stack = self.undo_stack[-80:]
        self.redo_stack.clear()
        self.history_link = group
        if group:
            QTimer.singleShot(450, lambda: self.release_history(group))
        self.undo_action.setEnabled(True)
        self.redo_action.setEnabled(False)
        self.save_timer.start()

    def release_history(self, group):
        if self.history_link == group:
            self.history_link = None

    def autosave(self):
        try:
            self.project.autosave()
        except (OSError, ProcessingError, ValueError) as exc:
            self.statusBar().showMessage(f'Autosave failed: {exc}')

    def undo(self):
        if self.undo_stack:
            label, state = self.undo_stack.pop()
            self.redo_stack.append((label, deepcopy(self.project.state())))
            self.restore_history(state, f'Undid {label.lower()}')

    def redo(self):
        if self.redo_stack:
            label, state = self.redo_stack.pop()
            self.undo_stack.append((label, deepcopy(self.project.state())))
            self.restore_history(state, f'Restored {label.lower()}')

    def restore_history(self, state, message):
        before = self.project.state()
        self.project = from_state(state, self.project.root)
        self.history_link = None
        editable = {'adjustments', 'curves', 'gradient_samples', 'gradient_anchor', 'capture_notes', 'color_gains',
                    'photometry_report', 'sky_solution', 'external_sky', 'local_masks', 'mixers', 'color_bands',
                    'channel_levels', 'edit_order', 'horizon_match', 'crop', 'rotation', 'resize_width', 'locked',
                    'star_overrides', 'red_samples'}
        changed = {key for key in before['recipe'] if before['recipe'][key] != state['recipe'][key]}
        if not self.current_frame():
            self.active_id = self.project.frames[0].id if self.project.frames else ''
        if before['frames'] != state['frames'] or before['strokes'] != state['strokes'] or changed - editable:
            self.invalidate()
            if self.view_source:
                self.request_preview()
        else:
            self.schedule_render()
        self.save_timer.start()
        self.refresh()
        self.statusBar().showMessage(message)

    def new_project(self):
        if self.project.frames and not self.project.root:
            answer = QMessageBox.question(self, 'New project', 'Start a new project and close the unsaved recipe?')
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.set_project(Project())

    def set_project(self, project):
        self.cancel()
        self.project = project
        self.thumbnails.clear()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.active_id = project.frames[0].id if project.frames else ''
        self.view_source, self.product = True, 'composite'
        self.preview_source = self.selection = self.masters = self.displayed = self.before = None
        self.trail_data = None
        self.pyramid = self.layout_shape = None
        self.full_preview = False
        self.viewport.set_photo(QImage(), reset=True)
        self.epoch += 1
        self.pending_render = False
        self.set_combo(self.product_choice, 'source')
        self.set_stage('Import')
        self.refresh()
        self.request_preview()
        if project.recovered:
            self.statusBar().showMessage('Recovered edits from the autosave journal.')

    def open_dialog(self):
        directory = QFileDialog.getExistingDirectory(self, 'Open a .nightscape project directory')
        if directory:
            self.open_project(directory)

    def open_project(self, directory):
        try:
            self.set_project(load_project(directory))
        except (ProcessingError, OSError) as exc:
            self.error('Open project', exc)

    def save_project(self, _checked=False, *, force=False, portable=False):
        directory = self.project.root
        if directory is None or force:
            name, _ = QFileDialog.getSaveFileName(self, 'Save Nightscape project',
                                                  str(directory or Path.home() / 'Untitled.nightscape'),
                                                  'Nightscape project (*.nightscape)')
            if not name:
                return
            directory = Path(name)
            if directory.suffix != '.nightscape':
                directory = Path(str(directory) + '.nightscape')
        try:
            self.project.save(directory, portable=portable)
            self.refresh()
            self.statusBar().showMessage(f'Saved {self.project.root.name}')
        except (ProcessingError, OSError, ValueError) as exc:
            self.error('Save project', exc)

    def import_dialog(self):
        patterns = ' '.join('*' + extension for extension in sorted(SUPPORTED))
        files, _ = QFileDialog.getOpenFileNames(self, 'Import photos', '', f'Photographs ({patterns});;All files (*)')
        if files:
            self.import_paths([Path(path) for path in files])
        else:
            self.set_stage(self.active_stage)

    def import_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Import photo folder')
        if folder:
            self.import_paths([Path(folder)])

    def import_paths(self, candidates):
        projects = [path for path in candidates if path.suffix in ('.nightscape', '.nightscape-project')
                    or path.name == 'project.json']
        if projects:
            self.open_project(projects[0])
            return
        if self.future:
            self.statusBar().showMessage('Finish or cancel the current job before importing more photos.')
            return
        files = list(expanded_paths(candidates))
        root, snapshot, epoch = self.project.root, deepcopy(self.project.state()), self.epoch
        def task(job):
            working = from_state(snapshot, root)
            additions = []
            for index, path in enumerate(files):
                job.report(f'Importing {path.name}', index / max(1, len(files)))
                additions.extend(working.add([path]))
            return additions
        def finished(additions):
            if epoch != self.epoch:
                return
            if not additions:
                self.statusBar().showMessage('No new supported images found.')
                return
            self.record('Import frames')
            self.project.frames.extend(additions)
            self.active_id = additions[0].id
            if len(self.project.frames) == len(additions):
                self.project.recipe.sky_reference = self.project.recipe.ground_reference = additions[0].id
            self.view_source = True
            self.set_combo(self.product_choice, 'source')
            self.set_stage('Import')
            self.invalidate()
            self.refresh()
            self.request_preview()
        self.start_job('Importing photos', task, finished)

    def chosen_frames(self):
        return [self.project.frames[index.row()] for index in self.table.selectionModel().selectedRows()]

    @staticmethod
    def frame_name(frame):
        return frame.metadata.get('source_name', Path(frame.path).name)

    def selected(self, current, _previous):
        if current.isValid() and 0 <= current.row() < len(self.project.frames):
            self.active_id = self.project.frames[current.row()].id
            self.refresh(model=False)
            if self.view_source:
                self.request_preview()

    def change_role(self, role):
        frames = self.chosen_frames() or ([self.current_frame()] if self.current_frame() else [])
        if not frames or all(frame.role == role for frame in frames):
            return
        self.record('Change frame role')
        for frame in frames:
            frame.role = role
            if frame.id == self.project.recipe.sky_reference and role not in SKY_ROLES:
                self.project.recipe.sky_reference = ''
            if frame.id == self.project.recipe.ground_reference and role not in GROUND_ROLES:
                self.project.recipe.ground_reference = ''
        dedicated = {Role.GROUND, Role.HDR, Role.FOCUS}
        current_ref = self.project.lookup(self.project.recipe.ground_reference)
        if role in dedicated and (current_ref is None or current_ref.role not in dedicated):
            self.project.recipe.ground_reference = frames[0].id
        self.invalidate()
        self.refresh()
        self.request_preview()

    def set_reference(self, branch):
        frame = self.current_frame()
        if not frame:
            return
        if not frame.included or frame.role not in (SKY_ROLES if branch == 'sky' else GROUND_ROLES):
            self.statusBar().showMessage('Choose an included frame with a compatible role.')
            return
        self.set_recipe(branch + '_reference', frame.id, branch + ' reference')
        self.refresh()

    def frame_menu(self, position):
        if not self.current_frame():
            return
        menu = QMenu(self)
        menu.addAction('Edit metadata…', self.metadata_dialog)
        menu.addAction('Relink source…', self.relink)
        menu.addAction('Inspect assessment…', self.frame_report)
        menu.addAction('Remove selected frames', self.remove_frames)
        menu.exec(self.table.viewport().mapToGlobal(position))

    def metadata_dialog(self):
        frame = self.current_frame()
        if not frame:
            return
        dialog = QDialog(self, windowTitle='Frame metadata')
        layout = QVBoxLayout(dialog)
        details = form()
        source = self.preview_source.metadata if self.preview_source and self.preview_source.coordinates.anchor == frame.id else {}
        metadata = source | frame.metadata
        fields = {}
        names = {'exposure': 'Exposure (s)', 'iso': 'ISO / gain', 'aperture': 'Aperture', 'focal_length': 'Focal length (mm)',
                 'capture_time': 'Capture time and offset', 'timezone': 'Timezone', 'camera_model': 'Camera', 'lens': 'Lens',
                 'filter': 'Filter identity', 'focus_distance': 'Focus distance', 'sensor_temperature': 'Sensor temperature (°C)'}
        numeric = {'exposure', 'iso', 'aperture', 'focal_length', 'focus_distance', 'sensor_temperature'}
        if frame.role == Role.HA:
            names['filter_bandwidth_nm'] = 'Filter bandwidth (nm)'
            numeric.add('filter_bandwidth_nm')
        for key, name in names.items():
            value = QLineEdit(str(metadata.get(key, '')))
            details.addRow(name, value)
            fields[key] = value
        grouping = QLineEdit(frame.group)
        session = QLineEdit(frame.session, maxLength=100)
        session.setToolTip('Set an observing-session name. Leave blank to infer the night from the recorded local capture time.')
        focus = QLineEdit(frame.focus)
        tracked = QCheckBox(checked=frame.tracked)
        meteor = QCheckBox(checked=frame.meteor)
        meteor.setToolTip('Exempt this sky frame from robust rejection. Use Keep transient or Reject trail for a local decision.')
        weight = number(.01, 100., .1, lambda _: None)
        weight.setValue(frame.weight)
        transfer = combo([('Automatic / embedded', 'auto'), ('Assume linear', 'linear'), ('Decode as sRGB', 'srgb')])
        self.set_combo(transfer, frame.transfer)
        for label, control in [('Group / panel', grouping), ('Capture session', session), ('Focus position ID', focus), ('Tracked', tracked),
                               ('Protect whole sky frame', meteor), ('Weight', weight), ('Input transfer', transfer)]:
            details.addRow(label, control)
        dark_bias = QCheckBox(checked=metadata.get('dark_contains_bias', True))
        flat_cal = QCheckBox(checked=metadata.get('flat_calibrated', False))
        if frame.role == Role.DARK:
            details.addRow('Dark contains bias', dark_bias)
        if frame.role == Role.FLAT:
            details.addRow('Flat already calibrated', flat_cal)
        layout.addLayout(details)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = deepcopy(frame.metadata)
        try:
            for key, field in fields.items():
                value = field.text().strip()
                if value:
                    values[key] = float(value) if key in numeric else value
                    if key in numeric and not np.isfinite(values[key]):
                        raise ValueError(f'{names[key]} must be finite.')
                    if key == 'filter_bandwidth_nm' and not 0 < values[key] <= 50:
                        raise ValueError('Enter a Ha bandwidth above zero and up to 50 nm.')
                else:
                    values.pop(key, None)
        except ValueError as exc:
            self.error('Frame metadata', exc)
            return
        self.record('Edit frame metadata')
        if frame.role == Role.DARK:
            values['dark_contains_bias'] = dark_bias.isChecked()
        if frame.role == Role.FLAT:
            values['flat_calibrated'] = flat_cal.isChecked()
        frame.metadata, frame.group, frame.focus = values, grouping.text().strip(), focus.text().strip()
        frame.session = session.text().strip()
        frame.tracked, frame.meteor = tracked.isChecked(), meteor.isChecked()
        frame.weight, frame.transfer = weight.value(), transfer.currentData()
        self.invalidate()
        self.request_preview()

    def relink(self):
        frame = self.current_frame()
        path, _ = QFileDialog.getOpenFileName(self, 'Locate the original source')
        if not path or not frame:
            return
        try:
            candidate = deepcopy(frame)
            candidate.relink(path)
            self.record('Relink source')
            frame.path, frame.identity = candidate.path, candidate.identity
            self.invalidate()
            self.refresh()
            self.request_preview()
        except (ProcessingError, OSError) as exc:
            self.error('Relink source', exc)

    def remove_frames(self):
        selected = {frame.id for frame in self.chosen_frames()}
        if not selected:
            return
        self.record('Remove frames')
        self.project.frames = [frame for frame in self.project.frames if frame.id not in selected]
        self.project.strokes = [stroke for stroke in self.project.strokes if stroke.anchor not in selected and stroke.source not in selected]
        recipe = self.project.recipe
        recipe.imported_masks = {key: entry for key, entry in recipe.imported_masks.items() if key not in selected}
        recipe.star_overrides = {key: entries for key, entries in recipe.star_overrides.items() if key not in selected}
        recipe.red_samples = {key: entries for key, entries in recipe.red_samples.items() if key not in selected}
        recipe.terrain_points = {key: points for key, points in recipe.terrain_points.items()
                                 if key not in selected and points.get('target') not in selected}
        recipe.local_masks = {scope: [mask for mask in masks if mask['anchor'] not in selected]
                              for scope, masks in recipe.local_masks.items()}
        for key in ('sky_reference', 'ground_reference'):
            if getattr(self.project.recipe, key) in selected:
                setattr(self.project.recipe, key, '')
        self.active_id = self.project.frames[0].id if self.project.frames else ''
        self.invalidate()
        self.refresh()
        self.request_preview()

    def invalidate(self):
        self.epoch += 1
        stale = []
        for branch, record in self.project.recipe.pinned.items():
            if record.get('signature') != pinned_signature(self.project, branch, record.get('anchor', '')):
                stale.append(branch)
        text = ('Kept result has changed dependencies: ' + ', '.join(stale) + '. Release or retain it at the next stack.'
                if stale else 'Inputs or registration settings changed. Stack again to update the result.')
        self.stack_note.setText(text)
        if self.masters:
            self.view_info.setText('Previous result · processing inputs changed')

    def set_recipe(self, key, value, label):
        if key == 'horizon_match' and 'Foreground' in self.project.recipe.locked:
            return
        if key in ('memory_mib', 'resize_width'):
            value = int(value)
        if value is None or value == getattr(self.project.recipe, key):
            return
        self.record(f'Change {label.lower()}', key)
        setattr(self.project.recipe, key, value)
        if key in ('rotation', 'resize_width', 'crop', 'horizon_match'):
            self.schedule_render()
        else:
            self.invalidate()
            if key in ('automatic_mask', 'invert_mask', 'feather', 'edge_shift', 'matte_edges') and self.view_source:
                self.request_preview()

    def set_adjustment(self, key, value):
        if self.scope in self.project.recipe.locked:
            self.refresh_scope()
            return
        if self.project.recipe.values(self.scope)[key] == value:
            return
        self.record(LABELS[key], (self.scope, key))
        values = self.project.recipe.adjustments.setdefault(self.scope, {})
        if value == SETTINGS[key][2]:
            values.pop(key, None)
        else:
            values[key] = value
        if not values:
            self.project.recipe.adjustments.pop(self.scope, None)
        if key == 'ha_amount' and value and self.masters is not None and self.masters.ha is None:
            self.invalidate()
            self.statusBar().showMessage('Stack again to register and prepare the assigned narrowband exposures.')
        else:
            self.schedule_render()

    def set_lock(self, locked):
        if self.scope not in ('Sky', 'Foreground') or locked == (self.scope in self.project.recipe.locked):
            return
        self.record('Lock adjustment scope' if locked else 'Unlock adjustment scope')
        if locked:
            self.project.recipe.locked.append(self.scope)
        else:
            self.project.recipe.locked.remove(self.scope)
        self.refresh_scope()

    def reset_scope(self):
        if self.scope in self.project.recipe.locked:
            self.statusBar().showMessage('Unlock this edit scope before resetting it.')
            return
        self.record('Reset edit scope')
        self.project.recipe.adjustments.pop(self.scope, None)
        self.project.recipe.edit_order.pop(self.scope, None)
        if self.scope == 'Foreground':
            self.project.recipe.horizon_match = 0.
            with QSignalBlocker(self.horizon_strength):
                self.horizon_strength.setValue(0.)
        self.project.recipe.curves.pop(self.scope, None)
        self.project.recipe.channel_levels.pop(self.scope, None)
        self.project.recipe.mixers.pop(self.scope, None)
        self.project.recipe.color_bands.pop(self.scope, None)
        self.project.recipe.local_masks.pop(self.scope, None)
        if self.scope == 'Sky':
            self.project.recipe.gradient_samples.clear()
            self.project.recipe.gradient_anchor = ''
            self.project.recipe.red_samples.clear()
        if self.scope == 'Stars':
            self.project.recipe.star_overrides.clear()
        self.refresh_scope()
        self.schedule_render()

    def edit_order_dialog(self):
        from nightscape.engine.edit import EDIT_BY_ID, EDIT_ORDER

        scope = self.scope
        if scope in self.project.recipe.locked:
            return
        dialog = QDialog(self, windowTitle=f'{scope} edit order')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('Operations run from top to bottom. The astronomical stretch stays at the end.', wordWrap=True))
        stages = QListWidget()
        stages.setAccessibleName(f'{scope} ordered edit operations')
        order = list(self.project.recipe.edit_order.get(scope, EDIT_ORDER))

        def refresh(row):
            stages.clear()
            for operation_id in order:
                operation = EDIT_BY_ID[operation_id]
                stages.addItem(operation.label)
                stages.item(stages.count()-1).setToolTip(operation.description)
            stages.setCurrentRow(row)

        def move(step):
            row = stages.currentRow()
            target = row + step
            if 0 <= row < len(order)-1 and 0 <= target < len(order)-1:
                order[row], order[target] = order[target], order[row]
                refresh(target)

        def reset():
            order[:] = EDIT_ORDER
            refresh(0)

        refresh(0)
        layout.addWidget(stages)
        actions = QHBoxLayout()
        actions.addWidget(button('Move earlier', lambda: move(-1)))
        actions.addWidget(button('Move later', lambda: move(1)))
        actions.addWidget(button('Restore default', reset))
        layout.addLayout(actions)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted or order == list(self.project.recipe.edit_order.get(scope, EDIT_ORDER)):
            return
        self.record(f'Reorder {scope} edit operations')
        if tuple(order) == EDIT_ORDER:
            self.project.recipe.edit_order.pop(scope, None)
        else:
            self.project.recipe.edit_order[scope] = order
        self.schedule_render()

    def curve_dialog(self):
        if self.scope in self.project.recipe.locked:
            return
        channels = self.project.recipe.curves.get(self.scope, {})
        dialog = QDialog(self, windowTitle=f'{self.scope} point curve')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('Enter one input, output pair per line. Input values must increase.', wordWrap=True))
        controls = combo(['Luminance', 'Red', 'Green', 'Blue'])
        layout.addWidget(controls)
        layout.addWidget(Histogram(self.preview_source if self.view_source else self.displayed))
        text = QTextEdit(acceptRichText=False)
        layout.addWidget(text)
        def change():
            text.setPlainText('\n'.join(f'{x:g}, {y:g}' for x, y in channels.get(controls.currentText(), [(0, 0), (1, 1)])))
        controls.currentIndexChanged.connect(change)
        change()
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                nodes = [[float(value) for value in line.split(',')] for line in text.toPlainText().splitlines() if line.strip()]
                if len(nodes) < 2 or any(len(node) != 2 or not np.isfinite(node).all() for node in nodes) or any(
                        a[0] >= b[0] for a, b in zip(nodes, nodes[1:])):
                    raise ValueError('Provide at least two finite point pairs with strictly increasing input.')
            except ValueError as exc:
                self.error('Point curve', exc)
                return
            self.record('Edit point curve')
            self.project.recipe.curves.setdefault(self.scope, {})[controls.currentText()] = nodes
            self.schedule_render()

    def crop_dialog(self):
        dialog = QDialog(self, windowTitle='Crop bounds')
        layout = QVBoxLayout(dialog)
        details = form()
        current = self.project.recipe.crop or [0, 0, 1, 1]
        values = []
        for label, value in zip(('Left (%)', 'Top (%)', 'Right (%)', 'Bottom (%)'), current):
            control = number(0., 100., .2, lambda _: None)
            control.setValue(value*100)
            details.addRow(label, control)
            values.append(control)
        layout.addLayout(details)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            bounds = [control.value()/100 for control in values]
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                self.error('Crop', 'Crop bounds must enclose an area.')
            else:
                self.set_recipe('crop', [] if bounds == [0, 0, 1, 1] else bounds, 'crop bounds')

    def set_glow_preset(self, preset):
        if preset not in ('Natural', 'Soft diffusion') or self.scope != 'Stars':
            return
        self.record('Apply glow preset')
        glow, radius, soft = (.24, 6, .35) if preset == 'Natural' else (.35, 13, .83)
        self.project.recipe.adjustments.setdefault('Stars', {}).update(glow=glow, glow_radius=radius, glow_softness=soft)
        self.refresh_scope()
        self.schedule_render()

    def keep(self, branch):
        if self.future or not self.masters or self.result_epoch != self.epoch:
            self.statusBar().showMessage('Complete a current stack before keeping its result.')
            return
        try:
            self.record(f'Keep {branch}')
            pin_branch(self.project, self.masters, branch)
            self.statusBar().showMessage(f'Kept {branch} result. Future stacks retain it until released.')
        except (ProcessingError, OSError) as exc:
            self.error('Keep result', exc)

    def release(self, branch):
        if branch in self.project.recipe.pinned:
            self.record(f'Release {branch}')
            self.project.recipe.pinned.pop(branch)
            self.invalidate()

    def save_snapshot(self):
        label, ok = QInputDialog.getText(self, 'Save snapshot', 'Snapshot name')
        if ok and label.strip():
            self.record('Save snapshot')
            state = deepcopy(self.project.state())
            state['snapshots'] = {}
            self.project.snapshots[label.strip()] = state

    def restore_snapshot(self):
        if not self.project.snapshots:
            self.statusBar().showMessage('This project has no saved snapshots.')
            return
        name, ok = QInputDialog.getItem(self, 'Restore snapshot', 'Snapshot', sorted(self.project.snapshots), editable=False)
        if ok:
            self.record('Restore snapshot')
            state = deepcopy(self.project.snapshots[name])
            state['snapshots'] = deepcopy(self.project.snapshots)
            self.restore_history(state, f'Restored snapshot {name}')

    def capture_notes(self):
        notes, ok = QInputDialog.getMultiLineText(self, 'Capture notes', 'Local project notes', self.project.recipe.capture_notes)
        if ok and notes != self.project.recipe.capture_notes:
            self.record('Edit capture notes')
            self.project.recipe.capture_notes = notes

    def start_job(self, name, task, callback):
        if self.future:
            self.statusBar().showMessage('A job is already running.')
            return False
        self.job = Job(progress=lambda message, fraction: self.messages.put((message, fraction)))
        self.callback = callback
        self.future = self.pool.submit(task, self.job)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.show()
        self.stack_button.setEnabled(False)
        self.statusBar().showMessage(name)
        return True

    def cancel(self):
        if self.job:
            self.job.cancel.set()
            self.statusBar().showMessage('Cancel requested…')

    def poll(self):
        self.poll_proof()
        if self.future is None:
            return
        while True:
            try:
                message, fraction = self.messages.get_nowait()
            except Empty:
                break
            self.statusBar().showMessage(message)
            self.progress.setValue(round(fraction*100))
        if not self.future.done():
            return
        future, callback = self.future, self.callback
        self.future = self.callback = self.job = None
        self.progress.hide()
        self.cancel_button.hide()
        self.stack_button.setEnabled(bool(self.project.frames))
        try:
            result = future.result()
        except Cancelled:
            self.statusBar().showMessage('Canceled. Previous results are still available.')
        except Exception as exc:
            self.statusBar().showMessage(str(exc))
            self.view_info.setText(str(exc))
        else:
            self.statusBar().showMessage('Ready')
            callback(result)
        if not self.future and self.pending_preview:
            self.pending_preview = False
            self.request_preview()
        if not self.future and self.pending_render:
            self.pending_render = False
            self.request_render()

    def request_preview(self):
        if not self.view_source:
            return
        frame = deepcopy(self.current_frame())
        if not frame:
            self.preview_source = self.selection = None
            self.trail_data = None
            self.viewport.set_photo(QImage(), reset=True)
            self.viewport_label.setText('No image')
            return
        if self.future:
            self.pending_preview = True
            return
        epoch, recipe, strokes, root = self.epoch, deepcopy(self.project.recipe), deepcopy(self.project.strokes), self.project.root
        old = self.preview_source if self.preview_source and self.preview_source.coordinates.anchor == frame.id else None
        old_transfer = old and old.metadata.get('_transfer_requested')
        review_overlay = self.overlay_choice.currentData() == 'Trail review'
        review, review_stack = None, None
        masters = self.masters
        if (review_overlay and masters and masters.sky and frame.id in masters.trail_reviews and
                not any(item.included and item.role in CALIBRATION_ROLES for item in self.project.frames)):
            anchor = masters.sky.image.coordinates.anchor
            expected = masters.report.get('trail_review_signature')
            if pinned_signature(self.project, 'sky', anchor, include_trails=False) == expected:
                review, review_stack = masters.trail_reviews[frame.id], masters.sky

        def task(job):
            if old is not None and old_transfer == frame.transfer:
                image = old
            else:
                image = load_image(frame.inspect(root), job, frame.transfer)
                image.coordinates = Coordinates(Space.DECODED, frame.id)
                image.metadata['_transfer_requested'] = frame.transfer
            imported = project_mask(root, recipe.imported_masks.get(frame.id), image.shape)
            initial = None
            if frame.role == Role.SKY and frame.tracked and not any(
                    stroke.anchor == frame.id and stroke.label in ('sky', 'ground', 'erase') for stroke in strokes):
                initial = (image.valid, 'Tracked sky-only source · entire valid field')
            selection = make_selection(image, frame.id, strokes, recipe, initial=initial, imported=imported, job=job)
            labels = trail_marks(image.shape, strokes, frame.id) if review_overlay else None
            residual = review_positive_residuals(image, selection.sky, review_stack, review, job) if review is not None else None
            return image, selection, (labels, residual) if review_overlay else None
        def finished(result):
            if self.view_source and self.active_id == frame.id and self.epoch == epoch:
                self.preview_source, self.selection, self.trail_data = result
                self.update_stack_note()
                from PyQt6.QtGui import QIcon, QPixmap
                from nightscape.engine.core import Image
                step = max(1, max(self.preview_source.shape) // 72)
                proxy = Image(self.preview_source.rgb[::step, ::step], self.preview_source.valid[::step, ::step])
                self.thumbnails[frame.id] = QIcon(QPixmap.fromImage(display_image(proxy)))
                row = next((i for i, candidate in enumerate(self.project.frames) if candidate.id == frame.id), -1)
                if row >= 0:
                    index = self.model.index(row, 1)
                    self.model.dataChanged.emit(index, index, [Qt.ItemDataRole.DecorationRole])
                self.refresh_display()
        self.start_job(f'Reading {self.frame_name(frame)}', task, finished)

    def start_stack(self):
        if self.future or not self.project.frames:
            return
        self.set_stage('Stack')
        epoch, revision = self.epoch, self.edit_revision
        snapshot = from_state(deepcopy(self.project.state()), self.project.root)
        def task(job):
            masters = process(snapshot, job)
            baseline = Recipe(mode=snapshot.recipe.mode, crop=snapshot.recipe.crop,
                              rotation=snapshot.recipe.rotation, resize_width=snapshot.recipe.resize_width)
            pyramid = PreviewPyramid(masters)
            before, shape = pyramid.render(baseline, 'composite', job)
            try:
                output, shape = pyramid.render(snapshot.recipe, 'composite', job)
                edit_error = None
            except ProcessingError as exc:
                if isinstance(exc, Cancelled):
                    raise
                output, edit_error = before, str(exc)
            return masters, pyramid, output, before, shape, edit_error
        def finished(result):
            if epoch != self.epoch:
                self.statusBar().showMessage('Inputs changed during stacking. Stack again to use the current recipe.')
                return
            self.masters, self.pyramid, self.displayed, self.before, self.layout_shape, edit_error = result
            self.full_preview = False
            self.result_epoch = epoch
            self.product = 'composite'
            self.view_source = False
            self.set_combo(self.product_choice, self.product)
            self.set_combo(self.tool, 'Pan')
            self.viewport.set_mode('Pan')
            self.refresh()
            self.refresh_display()
            self.set_stage('Edit')
            self.pages.setCurrentWidget(self.editor_page)
            count = len(self.masters.report['warnings'])
            self.stack_note.setText(self.masters.report['segmentation'])
            self.statusBar().showMessage(edit_error or (f'Stack complete · {count} to review in Processing report' if count else 'Stack complete'))
            if revision != self.edit_revision:
                self.request_render()
        self.start_job('Preparing stack', task, finished)

    def choose_product(self, product):
        if product != 'sky' and self.viewport.mode in (*STAR_PICK_TOOLS, RED_SAMPLE_TOOL):
            self.viewport.set_mode('Pan')
        if product == 'source':
            self.view_source = True
            self.set_combo(self.product_choice, 'source')
            self.request_preview()
            return
        if not self.masters:
            self.view_source = True
            self.set_combo(self.product_choice, 'source')
            self.statusBar().showMessage('Stack frames to create this product.')
            return
        self.product, self.view_source = product, False
        self.full_preview = False
        self.set_combo(self.product_choice, product)
        self.request_render()

    def schedule_render(self):
        self.edit_revision += 1
        if self.masters and not self.view_source:
            self.render_timer.start()

    def request_full_preview(self):
        if not self.view_source and self.masters and not self.full_preview:
            self.full_preview = True
            self.schedule_render()

    def request_render(self):
        if self.view_source or not self.masters:
            return
        if self.future:
            self.pending_render = True
            return
        masters, recipe = self.masters, deepcopy(self.project.recipe)
        pyramid = self.pyramid or PreviewPyramid(masters)
        product, revision, full = self.product, self.edit_revision, self.full_preview or self.viewport.mode == 'Gradient sample'
        def task(job):
            edited, shape = pyramid.render(recipe, product, job, full=full)
            before = None
            if product in ('composite', 'sky', 'foreground', 'stars'):
                initial = Recipe(mode=recipe.mode, crop=recipe.crop, rotation=recipe.rotation, resize_width=recipe.resize_width)
                before, _ = pyramid.render(initial, product, job, full=full or edited.shape == shape)
            return edited, before, shape
        def finished(result):
            if not self.view_source and product == self.product and revision == self.edit_revision and masters is self.masters:
                self.displayed, self.before, self.layout_shape = result
                self.refresh_display()
        self.start_job('Rendering preview', task, finished)

    def refresh_display(self):
        self.display_generation += 1
        self.pending_proof = None
        image = self.preview_source if self.view_source else self.displayed
        if image is None:
            return
        stretch, monitor, clipping = self.preview_stretch.value(), self.monitor_profile, self.clip_preview
        proof = self.print_proof if self.proof_action.isChecked() else None
        original = None if self.view_source else self.before
        gain = 1.
        if original is not None and self.match_brightness and original.shape == image.shape:
            from nightscape.engine.core import luminance
            stride = max(1, max(image.shape) // 400)
            region = np.s_[::stride, ::stride]
            base, edited = luminance(original.rgb[region]), luminance(image.rgb[region])
            usable = original.valid[region] & image.valid[region] & (base > .012) & (edited > .012)
            if usable.any():
                gain = float(np.clip(np.median(edited[usable] / base[usable]), .125, 8))

        def photos():
            photo = display_image(image, stretch, monitor, clipping, proof=proof)
            before = (display_image(original, stretch, monitor, exposure_gain=gain, proof=proof)
                      if original is not None else None)
            return photo, before

        if proof is not None:
            self.pending_proof = (self.display_generation, image, photos)
            self.view_info.setText(f'Preparing print proof · {self.proof_label}')
            self.start_proof_preview()
            return
        try:
            photo, before = photos()
        except ProcessingError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.show_display(image, photo, before)

    def start_proof_preview(self):
        if self.proof_future is None and self.pending_proof is not None:
            generation, image, task = self.pending_proof
            self.pending_proof = None
            self.proof_future = self.proof_pool.submit(task), generation, image

    def poll_proof(self):
        if self.proof_future is None:
            return
        future, generation, image = self.proof_future
        if not future.done():
            return
        self.proof_future = None
        current = self.preview_source if self.view_source else self.displayed
        if generation == self.display_generation and image is current:
            try:
                photo, before = future.result()
            except Exception as exc:
                self.view_info.setText(f'Print proof · {exc}')
            else:
                self.show_display(image, photo, before, self.proof_label)
        self.start_proof_preview()

    def show_display(self, image, photo, before, proof_label=''):
        size = image.shape if self.view_source or self.layout_shape is None else self.layout_shape
        self.viewport.set_photo(photo, before, layout_shape=size)
        self.viewport_label.setText(f'{size[1]:,} × {size[0]:,}')
        self.compare.setEnabled(before is not None)
        self.viewport.markers = []
        if self.viewport.mode == 'Gradient sample' and self.project.recipe.gradient_anchor == image.coordinates.anchor:
            self.viewport.markers = self.project.recipe.gradient_samples
        self.show_red_samples()
        self.show_star_marks()
        if self.view_source:
            name = self.frame_name(self.current_frame()) if self.current_frame() else 'Source'
            text = self.selection.confidence if self.selection else ''
            self.view_info.setText(f'{name}  ·  {text}')
        else:
            text = PRODUCT_LABELS.get(self.product, self.product.replace('-', ' ').capitalize())
            if self.masters and self.result_epoch != self.epoch:
                text += ' · processing settings changed'
            elif self.masters:
                sources = self.masters.report
                counts = []
                if self.product in ('composite', 'sky') and sources.get('sky'):
                    counts.append(f"{len(sources['sky']['sources'])} sky")
                if self.product in ('composite', 'foreground') and sources.get('ground'):
                    counts.append(f"{len(sources['ground']['sources'])} foreground")
                if counts:
                    text += '  ·  ' + ' + '.join(counts) + ' frames'
                if self.product == 'ha-signal' and 'continuum_multiplier' in image.metadata:
                    text += f" · scale {image.metadata['continuum_scale'] * image.metadata['continuum_multiplier']:.3f}"
                    text += ' · warm positive · blue negative'
                if self.product == 'red-emission' and 'red_nebula' in image.metadata:
                    fit = image.metadata['red_nebula']
                    mode = 'reviewed' if fit.get('reviewed') else 'automatic'
                    text += f" · {mode} continuum · {fit['model']}"
                    if fit['automatic_strength'] < 1.:
                        text += f" · broad red signal, {fit['automatic_strength']:.0%} strength"
            self.view_info.setText(text)
        if proof_label:
            self.view_info.setText(f'{self.view_info.text()} · Proof {proof_label}')
        self.update_overlay()

    def update_overlay(self):
        overlay = self.overlay_choice.currentData()
        if self.view_source and self.preview_source is not None and overlay == 'Trail review':
            labels, residual = self.trail_data or (None, None)
            self.viewport.overlay = trail_overlay(self.preview_source.shape, labels, residual, self.overlay_opacity.value())
        elif self.view_source and self.selection is not None and overlay != 'Off':
            self.viewport.overlay = overlay_image(self.selection, self.overlay_opacity.value(), overlay)
        else:
            self.viewport.overlay = QImage()
        self.viewport.update()

    def update_stack_note(self):
        if self.overlay_choice.currentData() == 'Trail review':
            text = 'Green keeps a sample. Pink excludes it.'
            if self.trail_data and self.trail_data[1] is not None:
                text += ' Amber shows bright residuals.'
            self.stack_note.setText(text)
        elif self.selection:
            self.stack_note.setText(self.selection.confidence)

    def change_overlay(self, overlay):
        if overlay == 'Trail review' and self.view_source:
            self.request_preview()
        self.update_overlay()
        self.update_stack_note()

    def compare_changed(self, checked):
        self.viewport.compare = checked
        self.viewport.update()

    def brush_shortcut(self):
        self.set_stage('Stack')
        self.pages.setCurrentWidget(self.stack_page)
        self.tool.setCurrentIndex(self.tool.findData('Sky brush'))

    def tool_changed(self, mode):
        if not mode:
            return
        if mode == 'Gradient sample':
            if not self.masters or not self.masters.sky:
                self.statusBar().showMessage('Stack a sky master before placing gradient samples.')
                self.set_combo(self.tool, 'Pan')
                mode = 'Pan'
            else:
                self.choose_product('sky')
                self.statusBar().showMessage('Click at least four separated regions of unobstructed sky.')
        elif mode != 'Pan':
            self.set_combo(self.overlay_choice, 'Trail review' if mode in TRAIL_TOOLS else 'Sky selection')
            self.choose_product('source')
        self.viewport.set_mode(mode)
        if mode != 'Pan':
            self.compare.setChecked(False)
        self.update_overlay()

    def stroke(self, points, radius, tool):
        if tool in ('Edit brush', 'Erase edit brush'):
            self.edit_stroke(points, radius, tool == 'Erase edit brush')
            return
        frame = self.current_frame()
        if not self.view_source or not frame or not self.preview_source or self.preview_source.coordinates.anchor != frame.id:
            self.statusBar().showMessage('Select and preview the source you want to paint.')
            return
        label = {'Sky brush': 'sky', 'Sky polygon': 'sky', 'Foreground brush': 'ground', 'Foreground polygon': 'ground',
                 'Erase correction': 'erase', 'Focus source': 'focus', 'Motion protection': 'motion', **TRAIL_TOOLS}[tool]
        if tool in TRAIL_TOOLS and frame.role not in SKY_ROLES:
            self.statusBar().showMessage('Choose a source with a sky role before marking a trail.')
            return
        anchor, source = frame.id, ''
        if label in ('motion', 'focus'):
            ground_ref = self.project.recipe.ground_reference
            if ground_ref and ground_ref != frame.id:
                self.statusBar().showMessage('Paint foreground overrides on the ground reference source.')
                return
            if label == 'focus':
                choices = [candidate for candidate in self.project.frames if candidate.included and candidate.role in GROUND_ROLES]
                name, ok = QInputDialog.getItem(self, 'Choose foreground source', 'Source', [self.frame_name(item) for item in choices], editable=False)
                if not ok:
                    return
                source = next(candidate.id for candidate in choices if self.frame_name(candidate) == name)
        self.record(tool if tool in TRAIL_TOOLS else f'Paint {label}')
        self.project.strokes.append(Stroke(anchor, points, radius, label, 'polygon' if tool.endswith('polygon') else 'brush', source=source))
        self.invalidate()
        self.request_preview()

    def gradient_point(self, x, y):
        recipe = self.project.recipe
        if 'Sky' in recipe.locked or not self.masters or not self.masters.sky or self.product != 'sky':
            return
        if recipe.crop or recipe.resize_width or recipe.rotation:
            self.statusBar().showMessage('Reset output geometry while picking gradient samples in the sky reference.')
            return
        anchor = self.masters.sky.image.coordinates.anchor
        self.record('Place gradient sample')
        if recipe.gradient_anchor != anchor:
            recipe.gradient_samples.clear()
        recipe.gradient_anchor = anchor
        recipe.gradient_samples.append([x, y])
        self.viewport.markers = recipe.gradient_samples
        self.viewport.update()
        if len(recipe.gradient_samples) >= 4:
            self.schedule_render()
        else:
            self.statusBar().showMessage(f'{len(recipe.gradient_samples)} of at least 4 background samples')

    def clear_gradient_samples(self):
        if self.project.recipe.gradient_samples and 'Sky' not in self.project.recipe.locked:
            self.record('Clear gradient samples')
            self.project.recipe.gradient_samples.clear()
            self.project.recipe.gradient_anchor = ''
            self.viewport.markers = []
            self.viewport.update()
            self.schedule_render()

    def start_red_sampling(self):
        if ('Sky' in self.project.recipe.locked or not self.masters or not self.masters.sky or
                self.result_epoch != self.epoch):
            return
        self.compare.setChecked(False)
        self.viewport.set_mode(RED_SAMPLE_TOOL)
        self.choose_product('sky')
        self.statusBar().showMessage('Sample at least four clear sky patches away from stars and red nebulosity.')

    def show_red_samples(self):
        if (self.viewport.mode != RED_SAMPLE_TOOL or self.view_source or self.product != 'sky' or
                not self.masters or not self.masters.sky):
            return
        from nightscape.engine.edit import output_mapping

        image = self.masters.sky.image
        records = self.project.recipe.red_samples.get(image.coordinates.anchor, [])
        matrix, (height, width) = output_mapping(image, self.project.recipe)
        inverse = np.linalg.inv(matrix)
        points = np.asarray(records).reshape(-1, 2) @ inverse[:2, :2].T + inverse[:2, 2]
        self.viewport.markers = [(x, y) for x, y in points if 0 <= x < width and 0 <= y < height]

    def pick_red_sample(self, x, y):
        from nightscape.engine.edit import output_mapping

        recipe = self.project.recipe
        if (self.future or self.view_source or self.product != 'sky' or 'Sky' in recipe.locked or
                not self.masters or not self.masters.sky or self.result_epoch != self.epoch):
            return
        image = self.masters.sky.image
        matrix, _ = output_mapping(image, recipe)
        point = matrix[:2, :2] @ (x, y) + matrix[:2, 2]
        px, py = np.rint(point).astype(int)
        if (not 5 <= px < image.width-5 or not 5 <= py < image.height-5 or
                not image.valid[py-5:py+6, px-5:px+6].all()):
            self.statusBar().showMessage('Choose a patch entirely inside valid sky.')
            return
        anchor = image.coordinates.anchor
        points = recipe.red_samples.get(anchor, [])
        if len(points) >= 64:
            self.statusBar().showMessage('This sky reference already has 64 continuum samples.')
            return
        if points and np.min(np.linalg.norm(np.asarray(points)-point, axis=1)) < 11.:
            self.statusBar().showMessage('Place the next sample in a separate patch of sky.')
            return
        self.record('Place RGB continuum sample')
        recipe.red_samples[anchor] = [*points, point.tolist()]
        self.show_red_samples()
        self.viewport.update()
        self.refresh_scope()
        self.schedule_render()
        self.statusBar().showMessage(f'{len(points)+1} continuum samples · at least four clear patches to fit')

    def clear_red_samples(self):
        if not self.masters or not self.masters.sky or 'Sky' in self.project.recipe.locked:
            return
        anchor = self.masters.sky.image.coordinates.anchor
        if self.project.recipe.red_samples.get(anchor):
            self.record('Use automatic RGB continuum')
            self.project.recipe.red_samples.pop(anchor)
            self.show_red_samples()
            self.viewport.update()
            self.refresh_scope()
            self.schedule_render()

    def start_star_pick(self, mode):
        if not self.masters or not self.masters.sky or self.result_epoch != self.epoch:
            self.statusBar().showMessage('Stack the current sky before marking stars.')
            return
        if 'Stars' in self.project.recipe.locked:
            return
        self.compare.setChecked(False)
        self.viewport.set_mode(mode)
        self.choose_product('sky')
        self.statusBar().showMessage('Click a measured star. Green includes it and red excludes it from the stellar effects.')

    def show_star_marks(self):
        from nightscape.engine.edit import output_mapping

        self.viewport.stellar_markers = []
        if self.viewport.mode not in STAR_PICK_TOOLS or self.view_source or self.product != 'sky' or not self.masters or not self.masters.sky:
            return
        image = self.masters.sky.image
        records = self.project.recipe.star_overrides.get(image.coordinates.anchor, [])
        if records:
            matrix, (height, width) = output_mapping(image, self.project.recipe)
            inverse = np.linalg.inv(matrix)
            points = np.asarray([record['point'] for record in records]) @ inverse[:2, :2].T + inverse[:2, 2]
            self.viewport.stellar_markers = [(x, y, record['include']) for (x, y), record in zip(points, records)
                                             if 0 <= x < width and 0 <= y < height]

    def pick_star_mark(self, x, y):
        from nightscape.engine.edit import output_mapping
        from nightscape.engine.stellar import closest_star, stars_near

        recipe = self.project.recipe
        if (self.future or self.proof_future or self.view_source or self.product != 'sky' or
                'Stars' in recipe.locked or not self.masters or not self.masters.sky or self.result_epoch != self.epoch):
            return
        image = self.masters.sky.image
        if self.displayed is None or self.displayed.coordinates.anchor != image.coordinates.anchor:
            return
        matrix, _ = output_mapping(image, recipe)
        point = matrix[:2, :2] @ (x, y) + matrix[:2, 2]
        anchor = image.coordinates.anchor
        records = list(recipe.star_overrides.get(anchor, []))
        points = np.asarray([record['point'] for record in records]).reshape(-1, 2)
        mode = self.viewport.mode
        if mode == 'Reset star':
            index = closest_star(points, point)
            if index is None:
                self.statusBar().showMessage('Click a marked star to restore its automatic selection.')
                return
            records.pop(index)
        else:
            nearby, chosen = stars_near(image, point)
            if chosen is None:
                self.statusBar().showMessage('Zoom in and click near the center of a measured star in the valid sky.')
                return
            star = nearby.points[chosen]
            index = closest_star(points, star)
            record = {'point': star.tolist(), 'include': mode == 'Include star'}
            if index is None:
                if len(records) >= 1000:
                    self.statusBar().showMessage('This sky reference already has 1,000 marked stars.')
                    return
                records.append(record)
            elif records[index]['include'] == record['include']:
                return
            else:
                records[index] = record
        self.record(mode)
        if records:
            recipe.star_overrides[anchor] = records
        else:
            recipe.star_overrides.pop(anchor, None)
        self.refresh_scope()
        self.show_star_marks()
        self.viewport.update()
        self.schedule_render()

    def clear_star_marks(self):
        if not self.masters or not self.masters.sky or 'Stars' in self.project.recipe.locked:
            return
        anchor = self.masters.sky.image.coordinates.anchor
        if self.project.recipe.star_overrides.get(anchor):
            self.record('Clear star marks')
            self.project.recipe.star_overrides.pop(anchor)
            self.refresh_scope()
            self.show_star_marks()
            self.viewport.update()
            self.schedule_render()

    def batch_export_dialog(self):
        if self.future:
            self.statusBar().showMessage('Finish the current job before starting a batch.')
            return
        from .batch import BatchExportDialog
        BatchExportDialog(self).exec()

    def export_dialog(self):
        if self.future:
            self.statusBar().showMessage('Wait for the current job before exporting.')
            return
        if not self.masters or self.result_epoch != self.epoch:
            self.statusBar().showMessage('Stack the current inputs before exporting.')
            self.set_stage(self.active_stage)
            return
        dialog = QDialog(self, windowTitle='Export product')
        layout = QVBoxLayout(dialog)
        fields = form()
        products = combo([(PRODUCT_LABELS.get(item, item.replace('-', ' ').capitalize()), item) for item in PRODUCTS])
        self.set_combo(products, self.product)
        formats = combo([('16-bit TIFF · sRGB ICC', ('tif', 16, False)),
                         ('16-bit TIFF · Custom RGB ICC', ('tif', 16, True)),
                         ('32-bit TIFF · Linear RGB ICC', ('tif', 32, False)),
                         ('32-bit FITS · Linear', ('fits', 32, False)),
                         ('JPEG · sRGB', ('jpg', 16, False)), ('PNG · sRGB', ('png', 16, False))])
        output_profile = QLineEdit(readOnly=True)
        intent = combo(ICC_INTENTS)
        self.set_combo(intent, 'relative')
        sharp = number(0., 100., 5., lambda _: None)
        sharp.setSuffix(' %')
        sharp.setToolTip('Apply print sharpening at a one-pixel radius after the final resize.')
        private = QCheckBox('Omit capture details')
        private.setToolTip('Use a minimal receipt without project paths, source identifiers or capture notes. Omit FITS sky coordinates.')

        def choose_icc():
            selected, _ = QFileDialog.getOpenFileName(dialog, 'Select RGB output profile', '', 'ICC profiles (*.icc *.icm)')
            if selected:
                output_profile.setText(selected)
                output_profile.setToolTip(selected)

        choose_profile = button('Browse…', choose_icc)
        profile_row = QHBoxLayout()
        profile_row.addWidget(output_profile)
        profile_row.addWidget(choose_profile)
        fields.addRow('Product', products)
        fields.addRow('Output', formats)
        fields.addRow('Output ICC', profile_row)
        fields.addRow('Rendering intent', intent)
        fields.addRow('Output sharpening', sharp)
        fields.addRow(private)
        choices = dialog_buttons(dialog)

        def update_options():
            _, bits, custom = formats.currentData()
            photographic = products.currentData() in PHOTO_PRODUCTS
            for widget in (output_profile, choose_profile, intent):
                widget.setEnabled(custom and photographic)
            sharp.setEnabled(bits == 16 and photographic)
            choices.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
                not custom or photographic and bool(output_profile.text()))

        formats.currentIndexChanged.connect(update_options)
        products.currentIndexChanged.connect(update_options)
        output_profile.textChanged.connect(update_options)
        update_options()
        layout.addLayout(fields)
        layout.addWidget(QLabel('Use Print proof settings in the View menu to inspect a print profile and its gamut.', wordWrap=True))
        layout.addWidget(choices)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            extension, bits, custom = formats.currentData()
            try:
                icc = read_profile(output_profile.text()) if custom else None
                rendering = intent.currentData() if custom else 'relative'
                if custom:
                    from nightscape.engine.color import rgb_transform
                    with rgb_transform('linear', icc, rendering):
                        pass
            except (ProcessingError, OSError) as exc:
                self.error('Output profile', exc)
                return
            base = self.project.root.stem if self.project.root and not private.isChecked() else 'Nightscape'
            path, _ = QFileDialog.getSaveFileName(self, 'Export image', f'{base}.{extension}', f'{extension.upper()} (*.{extension})')
            if path:
                destination = Path(path)
                if destination.suffix.lower() != '.' + extension:
                    destination = destination.with_suffix('.' + extension)
                self.export_to(destination, products.currentData(), bits, output_icc=icc, intent=rendering,
                               sharpen=sharp.value()/100 if sharp.isEnabled() else 0., private=private.isChecked())
        self.set_stage(self.active_stage)

    def export_to(self, path, product='composite', bits=16, *, output_icc=None, intent='relative', sharpen=0., private=False):
        if self.future or not self.masters or self.result_epoch != self.epoch:
            return False
        project = from_state(deepcopy(self.project.state()), self.project.root)
        masters = self.masters
        def task(job):
            image = render(masters, project.recipe, product, job)
            receipt = export_image(image, path, bits, (frame.source(project.root) for frame in project.frames), job,
                                   output_icc=output_icc, intent=intent, sharpen=sharpen, private=private)
            return processing_receipt(project, masters, receipt)
        def finished(report):
            self.set_stage('Export')
            info = report['export']
            message = f"Exported {Path(path).name} · {info['width']} × {info['height']} · {info['clipped_components']:,} clipped components"
            self.statusBar().showMessage(report.get('receipt_warning', message))
        return self.start_job('Exporting image', task, finished)

    def select_monitor(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select monitor ICC profile', '', 'ICC profiles (*.icc *.icm)')
        if not path:
            return
        try:
            profile = read_profile(path)
            convert(np.zeros((1, 1, 3), 'f4'), 'linear', profile)
            if self.print_proof is not None:
                proof_preview(np.zeros((1, 1, 3), 'f4'), self.print_proof, profile)
            self.monitor_profile = profile
            self.refresh_display()
        except (ProcessingError, OSError) as exc:
            self.error('Monitor profile', exc)

    def reset_monitor(self):
        self.monitor_profile = None
        self.refresh_display()

    def proof_settings(self):
        dialog = QDialog(self, windowTitle='Print proof settings')
        layout = QVBoxLayout(dialog)
        fields = form()
        path = QLineEdit(str(self.proof_path or ''), readOnly=True)
        path.setAccessibleName('Print ICC profile')

        def browse():
            selected, _ = QFileDialog.getOpenFileName(dialog, 'Select print ICC profile', '', 'ICC profiles (*.icc *.icm)')
            if selected:
                path.setText(selected)
                path.setToolTip(selected)

        picker = QHBoxLayout()
        picker.addWidget(path)
        picker.addWidget(button('Browse…', browse))
        fields.addRow('Print ICC', picker)
        intent = combo(ICC_INTENTS)
        settings = self.print_proof
        self.set_combo(intent, settings.intent if settings else 'relative')
        fields.addRow('Rendering intent', intent)
        paper = QCheckBox('Simulate paper and ink', checked=bool(settings and settings.paper))
        gamut = QCheckBox('Mark out-of-gamut colors in magenta', checked=bool(settings and settings.gamut))
        fields.addRow(paper)
        fields.addRow(gamut)
        layout.addLayout(fields)
        choices = dialog_buttons(dialog)
        accept = choices.button(QDialogButtonBox.StandardButton.Ok)
        accept.setEnabled(bool(path.text()))
        path.textChanged.connect(lambda selected: accept.setEnabled(bool(selected)))
        layout.addWidget(choices)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            contents = read_profile(path.text())
            settings = PrintProof(contents, intent.currentData(), paper.isChecked(), gamut.isChecked())
            proof_preview(np.full((1, 1, 3), .25, 'f4'), settings, self.monitor_profile)
            label = profile_description(contents)
        except (ProcessingError, OSError) as exc:
            self.error('Print profile', exc)
            return
        self.print_proof = settings
        self.proof_path = Path(path.text())
        self.proof_label = label
        self.settings.setValue('proof/profile', str(self.proof_path))
        self.settings.setValue('proof/intent', settings.intent)
        self.settings.setValue('proof/paper', settings.paper)
        self.settings.setValue('proof/gamut', settings.gamut)
        self.proof_action.setEnabled(True)
        self.proof_action.setChecked(True)
        self.toggle_proof(True)

    def restore_proof(self):
        path = self.settings.value('proof/profile', '', type=str)
        if not path:
            return
        try:
            contents = read_profile(path)
            label = profile_description(contents)
        except (OSError, ProcessingError):
            self.statusBar().showMessage('Choose a print ICC profile to replace the unavailable saved profile.')
            return
        self.proof_path = Path(path)
        self.proof_label = label
        self.print_proof = PrintProof(contents, self.settings.value('proof/intent', 'relative', type=str),
                                     self.settings.value('proof/paper', False, type=bool),
                                     self.settings.value('proof/gamut', False, type=bool))
        active = self.settings.value('proof/enabled', False, type=bool)
        self.proof_action.setEnabled(True)
        self.proof_action.setChecked(active)
        self.preview_stretch.setEnabled(not active)

    def toggle_proof(self, enabled):
        self.settings.setValue('proof/enabled', enabled)
        self.preview_stretch.setEnabled(not enabled)
        self.refresh_display()

    def toggle_theme(self, checked):
        self.settings.setValue('appearance/light', checked)
        theme(QApplication.instance(), not checked)
        self.viewport.update()

    def show_text(self, title, text):
        dialog = QDialog(self, windowTitle=title)
        dialog.resize(650, 520)
        layout = QVBoxLayout(dialog)
        viewer = QTextEdit(readOnly=True)
        viewer.setPlainText(text)
        layout.addWidget(viewer)
        layout.addWidget(button('Close', dialog.accept))
        dialog.exec()

    def frame_report(self):
        frame = self.current_frame()
        if frame:
            report = self.masters.report if self.masters else {}
            resolution = dict(report.get('quality', {}).get(frame.id, {}))
            fit = report.get('registration', {}).get(f'sky:{frame.id}')
            application = report.get('lens_profile', {}).get('sky_frames', {}).get(frame.id)
            session = report.get('capture_sessions', {}).get('sources', {}).get(frame.id)
            response = report.get('sky_response', {}).get('sources', {}).get(frame.id)
            if fit:
                resolution['sky_registration'] = fit
            if application:
                resolution['lens_profile_application'] = application
            if session:
                resolution['capture_session'] = session
            if response:
                resolution['sky_response'] = response
            self.show_text(self.frame_name(frame), json.dumps(resolution or frame.metadata, indent=2))

    def set_lens_profile(self, profile):
        data = profile.state() if profile else {}
        if data == self.project.recipe.lens_profile:
            return
        self.record('Apply lens profile' if profile else 'Clear lens profile')
        self.project.recipe.lens_profile = data
        if profile:
            self.project.recipe.sky_alignment = 'Camera rotation'
        self.invalidate()
        self.refresh()

    def open_lens_profile(self):
        from nightscape.engine.lens_profiles import read_lens_profile

        path, _ = QFileDialog.getOpenFileName(self, 'Open lens profile', '', 'Lens profile (*.json)')
        if not path:
            return
        try:
            self.set_lens_profile(read_lens_profile(path))
        except (ProcessingError, OSError) as exc:
            self.error('Open lens profile', exc)

    def export_lens_profile(self):
        profile = self.project.recipe.lens_profile
        if not profile:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Save lens profile', 'Nightscape lens profile.json', 'Lens profile (*.json)')
        if path:
            destination = Path(path)
            if destination.suffix.lower() != '.json':
                destination = destination.with_suffix('.json')
            try:
                atomic_json(destination, profile, overwrite=False)
                self.statusBar().showMessage(f'Saved lens profile {destination.name}')
            except (OSError, ValueError) as exc:
                self.error('Save lens profile', exc)

    def fit_lens_dialog(self):
        from nightscape.engine.lens_profiles import PROJECTIONS, calibrate_lens, read_lens_matches

        frame = self.current_frame()
        if not frame or self.future:
            return
        dialog = QDialog(self, windowTitle='Fit lens profile')
        layout, fields = QVBoxLayout(dialog), form()
        matches = QLineEdit(readOnly=True)
        name = QLineEdit(str(frame.metadata.get('lens') or 'My lens'))
        projection = combo(PROJECTIONS)
        field = number(8., 200., 1., lambda _: None)
        field.setValue(70.)
        fields.addRow('Profile name', name)
        fields.addRow('Projection', projection)
        fields.addRow('Approximate field (°)', field)
        fields.addRow('Matched stars', file_picker(self, matches, 'Choose matched star CSV', 'Star matches (*.csv)'))
        layout.addLayout(fields)
        layout.addWidget(QLabel(f'Fit the selected frame {self.frame_name(frame)} using decoded x, y and catalog RA, Dec. '
                                'Include stars in the center and across all four corners.', wordWrap=True))
        buttons = dialog_buttons(dialog)
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setEnabled(False)
        matches.textChanged.connect(lambda text: apply.setEnabled(bool(text and name.text().strip())))
        name.textChanged.connect(lambda text: apply.setEnabled(bool(matches.text() and text.strip())))
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            path = frame.inspect(self.project.root)
        except ProcessingError as exc:
            self.error('Fit lens profile', exc)
            return
        stamp, transfer = self.epoch, frame.transfer
        metadata, source = deepcopy(frame.metadata), Path(matches.text())
        options = {'field': field.value(), 'projection': projection.currentData(), 'name': name.text().strip()}

        def task(job):
            correspondences, digest = read_lens_matches(source)
            image = load_image(path, job=job, transfer=transfer)
            return calibrate_lens(image.shape, correspondences, metadata=image.metadata | metadata,
                                  digest=digest, job=job, **options)

        def finished(profile):
            if stamp == self.epoch:
                self.set_lens_profile(profile)
                self.show_text('Lens calibration', json.dumps(profile.measurement, indent=2))
        self.start_job('Calibrating the lens from matched stars', task, finished)

    def show_report(self):
        if self.masters:
            self.show_text('Processing report', json.dumps(self.masters.report, indent=2))
        else:
            self.statusBar().showMessage('The processing report is available after stacking.')

    def show_help(self):
        self.show_text('Nightscape workflow',
                       'Import photos or drop a folder onto the viewport. Confirm frame roles and references in Frames.\n\n'
                       'Open Stack and inspect the automatically proposed sky overlay. Paint Sky or Foreground corrections '
                       'in the source view. Double-click or press Enter to finish polygons.\n\n'
                       'Run Stack frames, then adjust Global, Sky, Foreground or Stars. Use the product selector to inspect '
                       'coverage, rejection or the blend mask. Save the project and export an image from File.\n\n'
                       'Ctrl+I import · Ctrl+O open · Ctrl+S save · Ctrl+Return stack · Ctrl+E export · Ctrl+Z undo\n'
                       'In the viewport: B sky brush · hold Space to pan · 0 fit · 1 actual pixels · V compare')

    def show_diagnostics(self):
        from nightscape.engine.external import diagnostics
        self.start_job('Checking external tools', lambda job: diagnostics(job),
                       lambda result: self.show_text('Installed tool capabilities', json.dumps(result, indent=2)))

    def error(self, title, error):
        QMessageBox.warning(self, title, str(error))

    def closeEvent(self, event):
        self.autosave()
        self.cancel()
        self.settings.setValue('window/geometry', self.saveGeometry())
        self.settings.setValue('window/docks', self.saveState())
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.proof_pool.shutdown(wait=False, cancel_futures=True)
        event.accept()

    def sky_operation_ready(self):
        if 'Sky' in self.project.recipe.locked:
            self.statusBar().showMessage('Unlock the Sky edit scope before applying this operation.')
            return False
        if self.future or not self.masters or not self.masters.sky or self.result_epoch != self.epoch:
            self.statusBar().showMessage('Compute the current unstretched sky master first.')
            return False
        return True

    def solve_dialog(self):
        from nightscape.engine.photometry import Astrometry
        if not self.sky_operation_ready():
            return
        dialog = QDialog(self, windowTitle='Solve sky locally')
        layout = QVBoxLayout(dialog)
        inputs = form()
        minimum = number(.1, 175., 1., lambda _: None)
        minimum.setValue(5.)
        maximum = number(.2, 179., 1., lambda _: None)
        maximum.setValue(115.)
        config = QLineEdit()
        config.setPlaceholderText('Default Astrometry.net configuration')
        inputs.addRow('Minimum field (°)', minimum)
        inputs.addRow('Maximum field (°)', maximum)
        inputs.addRow('Local index config', config)
        layout.addLayout(inputs)
        layout.addWidget(QLabel('Solves from measured stars using installed Astrometry.net indexes.', wordWrap=True))
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        masters, epoch = self.masters, self.epoch
        widths, path = (minimum.value(), maximum.value()), config.text().strip() or None
        def task(job):
            return Astrometry().solve(masters.sky.image, widths, path, job)
        def finished(result):
            if epoch != self.epoch or 'Sky' in self.project.recipe.locked:
                return
            solution, report = result
            self.record('Solve sky')
            self.project.recipe.sky_solution = {'cards': list(solution.cards), 'report': report,
                                                'signature': masters.report['signatures']['sky']}
            self.project.recipe.color_gains = [1., 1., 1.]
            self.project.recipe.photometry_report = {}
            self.schedule_render()
            self.show_text('Astrometry.net solution', json.dumps(report, indent=2))
        self.start_job('Checking Astrometry.net', task, finished)

    def photometry_dialog(self):
        from nightscape.engine.photometry import Catalog, Solution, calibrate_photometry, read_cards
        if not self.sky_operation_ready():
            return
        dialog = QDialog(self, windowTitle='Photometric color calibration')
        layout = QVBoxLayout(dialog)
        controls = form()
        catalog = QLineEdit()
        wcs = QLineEdit()
        response = QLineEdit()
        controls.addRow('Catalog CSV', file_picker(self, catalog, 'Open local RGB catalog', 'Catalog (*.csv)'))
        controls.addRow('Response ID', response)
        controls.addRow('WCS (optional)', file_picker(self, wcs, 'Open local WCS', 'WCS (*.wcs *.fits *.fit)'))
        layout.addLayout(controls)
        layout.addWidget(QLabel('The catalog must include a matching JSON manifest for the predicted camera and filter response.', wordWrap=True))
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        masters, epoch = self.masters, self.epoch
        saved = deepcopy(self.project.recipe.sky_solution)
        catalog_path, wcs_path, response_id = catalog.text().strip(), wcs.text().strip(), response.text().strip()
        if not catalog_path or not response_id:
            self.error('Photometric color calibration', 'Choose a catalog and enter its matching response ID.')
            return
        signature = masters.report['signatures']['sky']
        def task(job):
            if wcs_path:
                cards = read_cards(Path(wcs_path))
            elif saved.get('signature') == signature:
                cards = saved['cards']
            else:
                cards = masters.sky.image.metadata.get('wcs', [])
            solution = Solution.parse(cards, masters.sky.image.shape)
            job.report('Measuring catalog stars', .3)
            result = calibrate_photometry(masters.sky.image, solution, Catalog.load(catalog_path), response_id)
            return solution, result
        def finished(data):
            if epoch != self.epoch or 'Sky' in self.project.recipe.locked:
                return
            solution, result = data
            if result.confidence == 'review':
                self.show_text('Calibration requires review', json.dumps(result.receipt(), indent=2))
                answer = QMessageBox.question(self, 'Apply measured gains', 'Apply this low-confidence fit?')
                if answer != QMessageBox.StandardButton.Yes:
                    return
            self.record('Apply photometric calibration')
            self.project.recipe.sky_solution = {'cards': list(solution.cards), 'signature': signature}
            self.project.recipe.photometry_report = result.receipt()
            self.project.recipe.color_gains = result.gains
            self.schedule_render()
            if result.confidence != 'review':
                self.show_text('Photometric calibration', json.dumps(result.receipt(), indent=2))
        self.start_job('Checking catalog and WCS', task, finished)

    def clear_solution(self):
        if 'Sky' not in self.project.recipe.locked and (self.project.recipe.sky_solution or self.project.recipe.photometry_report):
            self.record('Clear WCS and photometry')
            self.project.recipe.sky_solution = {}
            self.project.recipe.photometry_report = {}
            self.project.recipe.color_gains = [1., 1., 1.]
            self.schedule_render()

    def external_dialog(self):
        from nightscape.engine.external import GraXpert, RCAstro, RC_OPERATIONS, ToolRequest, save_external_result
        if not self.sky_operation_ready():
            return
        if not self.project.root:
            self.statusBar().showMessage('Save the project before adding an external sky result.')
            return
        def probe(job):
            return GraXpert().probe(job=job), RCAstro().probe(job=job)
        def choose(capabilities):
            available = [(operation, capability) for capability in capabilities for operation in capability.operations]
            if not available:
                self.show_text('External sky tools', '\n'.join(f'{capability.tool}: {capability.detail}' for capability in capabilities))
                return
            dialog = QDialog(self, windowTitle='External sky processing')
            layout = QVBoxLayout(dialog)
            controls = form()
            operations = combo([(f'{capability.tool} · {RC_OPERATIONS.get(operation, operation)}', (operation, capability))
                                for operation, capability in available])
            model = QLineEdit()
            region = QLineEdit(placeholderText='left, top, right, bottom')
            strength = number(0., 1., .05, lambda _: None)
            strength.setValue(.5)
            controls.addRow('Operation', operations)
            controls.addRow('Installed model', model)
            controls.addRow('Sky rectangle (px)', region)
            controls.addRow('Strength', strength)
            layout.addLayout(controls)
            layout.addWidget(QLabel('Use a rectangle entirely inside valid sky. An empty rectangle uses the whole sky if it has full coverage.', wordWrap=True))
            def suggest():
                _, capability = operations.currentData()
                model.setText(capability.models[-1] if capability.models else '')
            operations.currentIndexChanged.connect(suggest)
            suggest()
            layout.addWidget(dialog_buttons(dialog))
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            try:
                region_text = region.text().strip()
                bounds = tuple(int(value.strip()) for value in region_text.split(',')) if region_text else None
                if bounds is not None and len(bounds) != 4:
                    raise ValueError('Enter exactly four integer rectangle coordinates.')
            except ValueError as exc:
                self.error('External sky processing', exc)
                return
            operation, capability = operations.currentData()
            tool = RCAstro() if capability.tool == 'RC Astro' else GraXpert()
            request = ToolRequest(operation, model.text().strip(), strength.value(), region=bounds)
            masters, epoch = self.masters, self.epoch
            project = from_state(deepcopy(self.project.state()), self.project.root)
            def run(job):
                result = tool.run(masters.sky.image, request, job)
                return save_external_result(project, result, masters.report['signatures']['sky'], job)
            def finished(operation):
                if self.epoch != epoch or 'Sky' in self.project.recipe.locked:
                    return
                self.record('Apply external sky operation')
                self.project.recipe.external_sky = operation
                self.refresh_products()
                self.schedule_render()
                self.show_text('External sky receipt', json.dumps(operation['receipt'], indent=2))
            self.start_job('Preparing external sky crop', run, finished)
        self.start_job('Checking external tools and licenses', probe, choose)

    def external_opacity(self):
        operation = self.project.recipe.external_sky
        if not operation or 'Sky' in self.project.recipe.locked:
            return
        value, ok = QInputDialog.getDouble(self, 'External sky opacity', 'Opacity', operation.get('opacity', 1.), 0., 1., 2)
        if ok:
            self.record('Change external sky opacity')
            operation['opacity'] = value
            self.schedule_render()

    def clear_external(self):
        if self.project.recipe.external_sky and 'Sky' not in self.project.recipe.locked:
            self.record('Clear external sky result')
            self.project.recipe.external_sky = {}
            self.refresh_products()
            self.schedule_render()

    def mosaic_dialog(self):
        from nightscape.engine.mosaic import PROJECTIONS, assemble
        panels = list(dict.fromkeys(frame.group for frame in self.project.frames if frame.included and frame.group))
        if len(panels) < 2:
            self.statusBar().showMessage('Assign at least two panel names using Group / panel in frame metadata.')
            return
        if self.future:
            return
        dialog = QDialog(self, windowTitle='Assemble nightscape panorama')
        layout = QVBoxLayout(dialog)
        controls = form()
        projection = combo(list(PROJECTIONS))
        self.set_combo(projection, 'Cylindrical')
        projection.setToolTip('Rectilinear keeps lines straight in narrower fields. Cylindrical suits wide horizons. '
                              'Equirectangular covers broad fields including 360° panoramas.')
        anchor = combo(panels)
        panel_list = QListWidget()
        panel_list.setAccessibleName('Enabled panorama panels in processing order')
        panel_list.setMaximumHeight(135)
        solutions = {}
        for name in panels:
            item = QListWidgetItem(name, panel_list)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setCheckState(Qt.CheckState.Checked)
        panel_list.setCurrentRow(0)

        def move_panel(offset):
            row = panel_list.currentRow()
            destination = row + offset
            if row >= 0 and 0 <= destination < panel_list.count():
                panel_list.insertItem(destination, panel_list.takeItem(row))
                panel_list.setCurrentRow(destination)

        def set_panel_wcs(clear=False):
            item = panel_list.currentItem()
            if item is None:
                return
            name = item.data(Qt.ItemDataRole.UserRole)
            if clear:
                solutions.pop(name, None)
                item.setText(name)
                item.setToolTip('')
            else:
                path, _ = QFileDialog.getOpenFileName(dialog, f'Choose decoded sky WCS for {name}', '',
                                                     'FITS WCS (*.wcs *.fit *.fits *.fts);;All files (*)')
                if path:
                    solutions[name] = Path(path)
                    item.setText(f'{name} · {Path(path).name}')
                    item.setToolTip(path)

        panel_controls = QHBoxLayout()
        for title, callback in [('Move up', lambda: move_panel(-1)), ('Move down', lambda: move_panel(1)),
                                ('Attach WCS…', set_panel_wcs), ('Clear WCS', lambda: set_panel_wcs(True))]:
            panel_controls.addWidget(button(title, callback))
        controls.addRow('Panels', panel_list)
        controls.addRow(panel_controls)

        def selected_panels():
            return [panel_list.item(row).data(Qt.ItemDataRole.UserRole) for row in range(panel_list.count())
                    if panel_list.item(row).checkState() == Qt.CheckState.Checked]

        def update_anchor(_):
            selected = anchor.currentData()
            anchor.clear()
            for name in selected_panels():
                anchor.addItem(name, name)
            if selected is not None:
                self.set_combo(anchor, selected)

        panel_list.itemChanged.connect(update_anchor)
        fov = number(8., 169., 1., lambda _: None)
        fov.setValue(70.)
        fov.setEnabled(not self.project.recipe.lens_profile)
        if self.project.recipe.lens_profile:
            fov.setToolTip('The active profile supplies the horizontal field for each panel.')
        width = QSpinBox(minimum=0, maximum=60000)
        level = QCheckBox('Estimate horizon level')
        level.setToolTip('Straighten the terrestrial panorama and apply the same orientation to the sky canvas.')
        crop_row = QHBoxLayout()
        crop = []
        for label, value in zip(('Left', 'Top', 'Right', 'Bottom'), (0., 0., 100., 100.)):
            bound = number(0., 100., .25, lambda _: None)
            bound.setSuffix(' %')
            bound.setValue(value)
            bound.setAccessibleName(f'{label} panorama crop bound')
            caption = QLabel(label)
            caption.setBuddy(bound)
            crop_row.addWidget(caption)
            crop_row.addWidget(bound)
            crop.append(bound)
        resume = QCheckBox('Resume reviewed geometry')
        sky_gradients = QCheckBox('Match smooth sky gradients', checked=True)
        sky_gradients.setToolTip('Correct a smooth brightness difference only when photographed sky overlaps support it.')
        work = QLineEdit()
        sky_time = QLineEdit(placeholderText='Use capture time if blank')
        sky_time.setToolTip('A different time requires a calibrated reference panel WCS. Enter ISO time with a UTC offset, such as 2026-08-12T04:25:00Z.')
        picker = QHBoxLayout()
        picker.addWidget(work)
        def browse():
            folder = QFileDialog.getExistingDirectory(self, 'Select panorama workspace')
            if folder:
                work.setText(folder)
        picker.addWidget(button('Browse…', browse))
        for label, control in [('Projection', projection), ('Reference panel', anchor), ('Sky reference time', sky_time),
                               ('Panel field (°)', fov), ('Canvas width (px)', width), ('Crop bounds', crop_row),
                               ('Work directory', picker)]:
            controls.addRow(label, control)
        controls.addRow(level)
        controls.addRow(sky_gradients)
        controls.addRow(resume)
        layout.addLayout(controls)
        layout.addWidget(QLabel(
            'The reference panel anchors the terrain. Attach its decoded sky WCS to render the sky at a different time. '
            'Zero width uses the Hugin canvas estimate.', wordWrap=True))
        buttons = dialog_buttons(dialog)
        buttons.accepted.disconnect()

        def accept():
            if not 2 <= len(selected_panels()) <= 24 or not work.text().strip():
                QMessageBox.warning(dialog, 'Panorama settings', 'Enable 2–24 panels and choose a panorama work directory.')
                return
            if crop[0].value() >= crop[2].value() or crop[1].value() >= crop[3].value():
                QMessageBox.warning(dialog, 'Panorama crop', 'The panorama crop bounds must enclose an area.')
                return
            dialog.accept()

        buttons.accepted.connect(accept)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        directory = Path(work.text().strip())
        target, _ = QFileDialog.getSaveFileName(self, 'Export floating panorama', 'Nightscape panorama.tif', 'Float TIFF (*.tif *.tiff)')
        if not target:
            return
        destination = Path(target)
        project = from_state(deepcopy(self.project.state()), self.project.root)
        order = selected_panels()
        options = {'projection': projection.currentData(), 'fov': fov.value(), 'width': width.value(), 'order': order,
                   'reference': anchor.currentData(), 'reference_time': sky_time.text().strip() or None,
                   'level': level.isChecked(), 'crop': [field.value()/100 for field in crop],
                   'match_sky_gradients': sky_gradients.isChecked(),
                   'resume': resume.isChecked(), 'panel_wcs': {name: solutions[name] for name in order if name in solutions}}
        def task(job):
            result = assemble(project, directory, **options, job=job)
            export_image(result.image, destination, 32, (frame.source(project.root) for frame in project.frames), job)
            return result
        def finished(result):
            self.displayed, self.before = result.image, None
            self.layout_shape = result.image.shape
            self.view_source = False
            self.refresh_display()
            self.view_info.setText(f'Panorama · {destination.name}')
            self.show_panorama_review(result)
        self.start_job('Preparing panorama panels', task, finished)

    def show_panorama_review(self, result):
        dialog = QDialog(self, windowTitle='Panorama review')
        dialog.resize(880, 570)
        layout = QVBoxLayout(dialog)
        tabs = QTabWidget()
        page = QWidget()
        preview = QVBoxLayout(page)
        name = result.report['seam_review']['image']
        path = result.directory / name
        photo = QImage(str(path))
        picture = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        picture.setAccessibleName('Panorama overlap and skyline disagreement map')
        if not photo.isNull():
            picture.setPixmap(QPixmap.fromImage(photo.scaled(840, 450, Qt.AspectRatioMode.KeepAspectRatio,
                                                               Qt.TransformationMode.SmoothTransformation)))
        preview.addWidget(picture, 1)
        preview.addWidget(QLabel('Red marks coverage gaps. Green marks skyline disagreement. '
                                 'Blue marks color or detail disagreement in overlaps.', wordWrap=True))
        if result.report.get('crop_pixels'):
            preview.addWidget(QLabel('The seam map shows the full canvas. The exported TIFF uses the selected crop.'))
        preview.addWidget(QLabel(str(path), textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse))
        tabs.addTab(page, 'Seams')
        receipt = QTextEdit(readOnly=True)
        receipt.setPlainText(json.dumps(result.report, indent=2))
        tabs.addTab(receipt, 'Processing report')
        layout.addWidget(tabs)
        layout.addWidget(button('Close', dialog.accept))
        dialog.exec()

    def hugin_dialog(self):
        from nightscape.engine.mosaic import open_in_hugin
        path, _ = QFileDialog.getOpenFileName(self, 'Open panorama geometry in Hugin', '', 'Hugin project (*.pto)')
        if path:
            try:
                open_in_hugin(path)
            except (ProcessingError, OSError) as exc:
                self.error('Open Hugin', exc)



    def toggle_clipping(self, checked):
        self.clip_preview = checked
        self.refresh_display()
        if checked:
            self.statusBar().showMessage('Orange shows highlights above 1. Blue shows components below 0.')

    def channel_mixer(self):
        if self.scope in self.project.recipe.locked:
            return
        dialog = QDialog(self, windowTitle='RGB channel mixer')
        layout = QVBoxLayout(dialog)
        matrix = self.project.recipe.mixers.get(self.scope, np.eye(3).tolist())
        values = []
        labels = form()
        for out, name in enumerate(('Red', 'Green', 'Blue')):
            row = QHBoxLayout()
            outputs = []
            for source in range(3):
                field = number(-4., 4., .05, lambda _: None)
                field.setValue(matrix[out][source])
                field.setAccessibleName(f'{name} output, {("red", "green", "blue")[source]} input')
                row.addWidget(field)
                outputs.append(field)
            labels.addRow(name + ' output', row)
            values.append(outputs)
        layout.addWidget(QLabel('Each row mixes the red, green and blue input channels in that order.', wordWrap=True))
        layout.addLayout(labels)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.record('Edit RGB channel mixer')
            self.project.recipe.mixers[self.scope] = [[cell.value() for cell in row] for row in values]
            self.schedule_render()

    def hsl_dialog(self):
        if self.scope in self.project.recipe.locked:
            return
        dialog = QDialog(self, windowTitle='HSL color mixer')
        layout = QVBoxLayout(dialog)
        bands = self.project.recipe.color_bands.get(self.scope, np.zeros((6, 3)).tolist())
        controls, values = form(), []
        for index, name in enumerate(('Red', 'Yellow', 'Green', 'Cyan', 'Blue', 'Magenta')):
            row = QHBoxLayout()
            cells = []
            for channel, control in enumerate(('Hue', 'Saturation', 'Luminance')):
                field = number(-1., 1., .05, lambda _: None)
                field.setAccessibleName(name + ' ' + control)
                field.setValue(bands[index][channel])
                row.addWidget(field)
                cells.append(field)
            controls.addRow(name, row)
            values.append(cells)
        layout.addWidget(QLabel('Hue, saturation and luminance for each color band. Hue ranges from −60° to +60°.', wordWrap=True))
        layout.addLayout(controls)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.record('Edit HSL color mixer')
            self.project.recipe.color_bands[self.scope] = [[cell.value() for cell in row] for row in values]
            self.schedule_render()

    def scope_coordinates(self):
        if self.scope in self.project.recipe.locked or not self.masters or self.result_epoch != self.epoch:
            self.statusBar().showMessage('A current result and unlocked edit scope are required.')
            return None
        masters = self.masters
        if self.scope in ('Sky', 'Stars'):
            branch = masters.sky
        elif self.scope == 'Foreground':
            branch = masters.ground
        else:
            branch = masters.sky if self.project.recipe.mode in (Mode.SKY, Mode.SKY_ONLY) else masters.ground
            branch = branch or masters.sky or masters.ground
        if not branch:
            self.statusBar().showMessage('This scope has no registered image.')
            return None
        coordinates = branch.image.coordinates
        return Coordinates(Space.COMPOSITE, coordinates.anchor) if self.scope == 'Global' and masters.sky and masters.ground else coordinates

    def local_mask_dialog(self):
        coordinates = self.scope_coordinates()
        if coordinates is None:
            return
        dialog = QDialog(self, windowTitle='Add local edit mask')
        layout, fields = QVBoxLayout(dialog), form()
        defaults = {'Linear': ('start x, start y, end x, end y', '0.2, 0.6, 0.8, 0.6'),
                    'Radial': ('center x, center y, radius x, radius y', '0.5, 0.5, 0.35, 0.35'),
                    'Luminance': ('lower, upper, feather', '0.04, 0.5, 0.03'),
                    'Color': ('hue degrees, hue width, minimum saturation', '0, 55, 0.15')}
        kind = combo(list(defaults))
        operation = combo(['Replace', 'Add', 'Intersect', 'Subtract'])
        invert = QCheckBox()
        params = QLineEdit()
        helper = QLabel(wordWrap=True)
        def reset():
            description, values = defaults[kind.currentData()]
            helper.setText(description)
            params.setText(values)
        kind.currentIndexChanged.connect(reset)
        reset()
        fields.addRow('Mask type', kind)
        fields.addRow('Combine', operation)
        fields.addRow('Invert', invert)
        fields.addRow('Parameters', params)
        layout.addLayout(fields)
        layout.addWidget(helper)
        layout.addWidget(QLabel('Spatial coordinates use 0–1 across the reference canvas.', wordWrap=True))
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            values = [float(value) for value in params.text().split(',')]
            expected = 4 if kind.currentData() in ('Linear', 'Radial') else 3
            if len(values) != expected or not np.isfinite(values).all():
                raise ValueError(f'Enter {expected} finite parameters.')
            mask = {'kind': kind.currentData(), 'values': values, 'combine': operation.currentData(),
                    'invert': invert.isChecked(), 'anchor': coordinates.anchor, 'space': coordinates.space.value}
        except ValueError as exc:
            self.error('Local mask', exc)
            return
        self.record('Add local edit mask')
        self.project.recipe.local_masks.setdefault(self.scope, []).append(mask)
        self.schedule_render()

    def start_edit_brush(self, erase):
        if self.scope_coordinates() is None:
            return
        recipe = self.project.recipe
        if recipe.crop or recipe.resize_width or recipe.rotation:
            self.statusBar().showMessage('Reset output crop, rotation or resize while placing new reference-space brush strokes.')
            return
        product = {'Global': 'composite', 'Sky': 'sky', 'Foreground': 'foreground', 'Stars': 'sky'}[self.scope]
        self.choose_product(product)
        self.compare.setChecked(False)
        self.viewport.set_mode('Erase edit brush' if erase else 'Edit brush')
        self.statusBar().showMessage('Paint on the current reference canvas. Adjust radius in Stack setup.')

    def edit_stroke(self, points, radius, erase):
        coordinates = self.scope_coordinates()
        if coordinates is None or self.view_source or self.future:
            return
        recipe = self.project.recipe
        if recipe.crop or recipe.resize_width or recipe.rotation:
            self.statusBar().showMessage('Reset output geometry before adding reference-space brush strokes.')
            return
        product = {'Global': 'composite', 'Sky': 'sky', 'Foreground': 'foreground', 'Stars': 'sky'}[self.scope]
        if self.product != product:
            self.statusBar().showMessage('Select the viewport product for this adjustment scope.')
            return
        self.record('Erase local adjustment paint' if erase else 'Paint local adjustment mask')
        recipe.local_masks.setdefault(self.scope, []).append({
            'kind': 'Brush', 'values': [radius], 'points': points, 'combine': 'Subtract' if erase else 'Add',
            'invert': False, 'anchor': coordinates.anchor, 'space': coordinates.space.value,
        })
        self.schedule_render()

    def clear_local_masks(self):
        if self.project.recipe.local_masks.get(self.scope) and self.scope not in self.project.recipe.locked:
            self.record('Clear local edit masks')
            self.project.recipe.local_masks.pop(self.scope, None)
            self.schedule_render()

    def save_preset(self):
        from nightscape.engine.presets import save_scoped_preset
        path, _ = QFileDialog.getSaveFileName(self, f'Save {self.scope} preset', 'Nightscape preset.json', 'Preset (*.json)')
        if path:
            try:
                save_scoped_preset(path, self.project.recipe, self.scope)
            except (OSError, ValueError, ProcessingError) as exc:
                self.error('Save preset', exc)

    def open_preset(self):
        from nightscape.engine.presets import apply_scoped_presets, read_scoped_preset
        if self.scope in self.project.recipe.locked:
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Apply scoped preset', '', 'Preset (*.json)')
        if not path:
            return
        try:
            preset = read_scoped_preset(path)
            if preset.scope != self.scope:
                raise ProcessingError(f'This preset is for {preset.scope}. Select the corresponding scope first.')
            state = apply_scoped_presets(self.project, (preset,)).state()
            self.record('Apply scoped preset')
            self.restore_history(state, f'Applied {self.scope} preset')
        except (OSError, ProcessingError) as exc:
            self.error('Apply preset', exc)


    def toggle_comparison_brightness(self, checked):
        self.match_brightness = checked
        self.refresh_display()

    def import_mask(self):
        frame = self.current_frame()
        if not frame or not self.project.root or not self.preview_source or self.preview_source.coordinates.anchor != frame.id:
            self.statusBar().showMessage('Save the project and preview the source that the PNG mask belongs to.')
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Import anchored sky selection', '', 'Grayscale PNG (*.png)')
        if not path:
            return
        try:
            before = deepcopy(self.project.recipe.imported_masks)
            self.project.import_sky_mask(frame.id, path, self.preview_source.shape)
            record = self.project.recipe.imported_masks[frame.id]
            self.project.recipe.imported_masks = before
            self.record('Import sky mask')
            self.project.recipe.imported_masks[frame.id] = record
            self.invalidate()
            self.request_preview()
        except (ProcessingError, OSError, ValueError) as exc:
            self.error('Import sky mask', exc)

    def remove_imported_mask(self):
        if self.active_id in self.project.recipe.imported_masks:
            self.record('Remove imported sky selection')
            self.project.recipe.imported_masks.pop(self.active_id)
            self.invalidate()
            self.request_preview()

    def terrain_controls(self):
        source = self.current_frame()
        target = self.project.lookup(self.project.recipe.ground_reference)
        if not source or not target or source.id == target.id:
            self.statusBar().showMessage('Choose a ground reference, then select a different source to align.')
            return
        dialog = QDialog(self, windowTitle='Terrain control points')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f'Source: {self.frame_name(source)}  ·  Reference: {self.frame_name(target)}', wordWrap=True))
        layout.addWidget(QLabel('Enter one source x, source y, reference x, reference y match per line. Use at least three spread-out matches on real terrain.', wordWrap=True))
        field = QTextEdit(acceptRichText=False)
        entry = self.project.recipe.terrain_points.get(source.id, {})
        field.setPlainText('\n'.join(', '.join(f'{value:g}' for value in point) for point in entry.get('points', [])))
        layout.addWidget(field)
        layout.addWidget(QLabel('Clear the list to return to automatic or fixed-terrain alignment.', wordWrap=True))
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            points = [[float(part) for part in line.split(',')] for line in field.toPlainText().splitlines() if line.strip()]
            if points and (not 3 <= len(points) <= 150 or any(len(point) != 4 or not np.isfinite(point).all() for point in points)):
                raise ValueError('Enter 3–150 rows of four finite decoded-pixel coordinates.')
        except ValueError as exc:
            self.error('Terrain control points', exc)
            return
        self.record('Edit terrain control points')
        if points:
            self.project.recipe.terrain_points[source.id] = {'target': target.id, 'points': points}
        else:
            self.project.recipe.terrain_points.pop(source.id, None)
        self.invalidate()


    def solve_catalog_dialog(self):
        from nightscape.engine.photometry import Catalog, solve_local_catalog
        if not self.sky_operation_ready():
            return
        recipe = self.project.recipe
        lens = frame_lens(self.masters.sky.image, recipe)
        if lens.projection != 'Rectilinear' or lens.k1 or lens.k2:
            self.statusBar().showMessage('The catalog solver requires a rectilinear image with negligible residual distortion.')
            return
        dialog = QDialog(self, windowTitle='Solve sky from a local catalog')
        layout, fields = QVBoxLayout(dialog), form()
        catalog = QLineEdit()
        ra = number(0., 360., .25, lambda _: None)
        dec = number(-89., 89., .25, lambda _: None)
        fov = number(3.1, 142.9, 1., lambda _: None)
        fov.setValue(60.)
        epoch = QLineEdit(placeholderText='Optional, e.g. 2025.75')
        fields.addRow('Local catalog', file_picker(self, catalog, 'Open regional catalog', 'Catalog (*.csv)'))
        fields.addRow('Approximate RA (°)', ra)
        fields.addRow('Approximate Dec (°)', dec)
        fields.addRow('Measured field (°)', fov)
        fields.addRow('Capture epoch', epoch)
        layout.addLayout(fields)
        layout.addWidget(QLabel('Use a regional catalog near the image center and a measured horizontal field. No separate solver is needed.', wordWrap=True))
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted or not catalog.text().strip():
            return
        try:
            time = float(epoch.text()) if epoch.text().strip() else None
            if time is not None and not 1800 < time < 2300:
                raise ValueError('Provide a decimal capture year between 1800 and 2300.')
        except ValueError as exc:
            self.error('Solve from local catalog', exc)
            return
        masters, stamp = self.masters, self.epoch
        source, pointing, scale = catalog.text().strip(), (ra.value(), dec.value()), fov.value()
        def task(job):
            return solve_local_catalog(masters.sky.image, Catalog.load(source), pointing, scale, time, job)
        def finished(result):
            if stamp != self.epoch or 'Sky' in self.project.recipe.locked:
                return
            solution, report = result
            self.record('Solve sky from catalog')
            self.project.recipe.sky_solution = {'cards': list(solution.cards), 'report': report,
                                                'signature': masters.report['signatures']['sky']}
            self.project.recipe.color_gains = [1., 1., 1.]
            self.project.recipe.photometry_report = {}
            self.schedule_render()
            self.show_text('Local catalog solve', json.dumps(report, indent=2))
        self.start_job('Matching the regional star catalog', task, finished)


    def suggest_groups(self):
        from nightscape.engine.importing import suggest
        if self.future or not self.project.frames:
            return
        selected = self.chosen_frames() if len(self.chosen_frames()) > 1 else self.project.frames
        project = from_state(deepcopy(self.project.state()), self.project.root)
        frames = [project.lookup(frame.id) for frame in selected]
        epoch = self.epoch
        def done(result):
            if not result:
                self.statusBar().showMessage('No grouping evidence found. Assign roles and panel names using Frames.')
                return
            if self.epoch != epoch:
                return
            lines = []
            for suggestion in result:
                frame = self.project.lookup(suggestion.frame)
                if not frame:
                    continue
                session = f' · session {suggestion.session}' if suggestion.session else ''
                lines.append(f'{self.frame_name(frame)} → {suggestion.role or frame.role} {suggestion.group}{session}\n  {suggestion.reason}')
            self.show_text('Proposed frame roles and capture groups', '\n'.join(lines))
            answer = QMessageBox.question(self, 'Apply import suggestions',
                                          'Apply the suggested roles and fill missing group and session names?')
            if answer != QMessageBox.StandardButton.Yes:
                return
            self.record('Apply import grouping')
            for suggestion in result:
                frame = self.project.lookup(suggestion.frame)
                if not frame:
                    continue
                if suggestion.role and frame.role == Role.BOTH:
                    frame.role = suggestion.role
                if suggestion.group and not frame.group:
                    frame.group = suggestion.group
                if suggestion.session and not frame.session:
                    frame.session = suggestion.session
            selected_sky = self.project.lookup(self.project.recipe.sky_reference)
            selected_ground = self.project.lookup(self.project.recipe.ground_reference)
            if selected_sky and selected_sky.role not in SKY_ROLES:
                self.project.recipe.sky_reference = ''
            if selected_ground and selected_ground.role not in GROUND_ROLES:
                self.project.recipe.ground_reference = ''
            self.invalidate()
            self.refresh()
        self.start_job('Reading capture metadata and grouping evidence', lambda job: suggest(project, frames, job), done)


    def channel_levels(self):
        if self.scope in self.project.recipe.locked:
            return
        dialog = QDialog(self, windowTitle=f'{self.scope} channel levels')
        layout, controls = QVBoxLayout(dialog), form()
        current = self.project.recipe.channel_levels.get(self.scope, [[0, 1, 1] for _ in range(3)])
        rows = []
        for i, color in enumerate(('Red', 'Green', 'Blue')):
            row, values = QHBoxLayout(), []
            for index, (label, bounds) in enumerate((('black', (-1., 1.)), ('midpoint', (.1, 4.)), ('white', (.01, 16.)))):
                field = number(*bounds, .02, lambda _: None)
                field.setAccessibleName(f'{color} channel {label} level')
                field.setValue(current[i][index])
                row.addWidget(field)
                values.append(field)
            controls.addRow(color, row)
            rows.append(values)
        layout.addWidget(QLabel('From left to right, each row sets black, midpoint and white.', wordWrap=True))
        layout.addLayout(controls)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        result = [[item.value() for item in row] for row in rows]
        if any(row[2] <= row[0] for row in result):
            self.error('Channel levels', 'Each white point must be higher than its black point.')
            return
        self.record('Edit channel levels')
        self.project.recipe.channel_levels[self.scope] = result
        self.schedule_render()

    def start_neutral_sample(self):
        if self.scope in self.project.recipe.locked or not self.masters:
            self.statusBar().showMessage('A current result and an unlocked scope are required.')
            return
        if self.scope == 'Stars':
            self.statusBar().showMessage('Choose the Sky scope to sample a neutral region for white balance.')
            return
        product = {'Global': 'composite', 'Sky': 'sky', 'Foreground': 'foreground'}[self.scope]
        if self.product_choice.findData(product) < 0 or not self.product_choice.model().item(self.product_choice.findData(product)).isEnabled():
            self.statusBar().showMessage('This adjustment scope has no rendered product.')
            return
        self.choose_product(product)
        self.compare.setChecked(False)
        self.viewport.set_mode('Neutral sample')
        self.statusBar().showMessage('Click a neutral, unsaturated area in the current image.')

    def pick_sample(self, x, y):
        if self.viewport.mode == 'Gradient sample':
            self.gradient_point(x, y)
        elif self.viewport.mode == 'Neutral sample':
            self.pick_neutral(x, y)
        elif self.viewport.mode == RED_SAMPLE_TOOL:
            self.pick_red_sample(x, y)
        elif self.viewport.mode in STAR_PICK_TOOLS:
            self.pick_star_mark(x, y)

    def pick_neutral(self, x, y):
        if self.future or self.view_source or self.before is None or self.scope in self.project.recipe.locked:
            return
        image = self.before
        native_height, native_width = self.layout_shape or image.shape
        px, py = int(round((x+.5)*image.width/native_width-.5)), int(round((y+.5)*image.height/native_height-.5))
        region = np.s_[max(0, py-4):py+5, max(0, px-4):px+5]
        valid = image.valid[region]
        pixels = image.rgb[region][valid]
        safe = np.all((pixels > .003) & (pixels < .95), axis=1)
        if safe.sum() < 9:
            self.statusBar().showMessage('Choose a brighter neutral patch with valid unsaturated pixels.')
            return
        red, green, blue = np.median(pixels[safe], axis=0)
        r, b = np.log2(green/red), np.log2(green/blue)
        temperature = float(np.clip((r-b)/2, -1, 1))
        tint = float(np.clip((r+b)/1.48, -1, 1))
        self.record('Sample neutral white balance')
        self.project.recipe.adjustments.setdefault(self.scope, {}).update(temperature=temperature, tint=tint)
        self.viewport.set_mode('Pan')
        self.refresh_scope()
        self.schedule_render()

def file_picker(window, field, title, filter_):
    line = QHBoxLayout()
    line.setContentsMargins(0, 0, 0, 0)
    line.addWidget(field)
    def visit():
        value, _ = QFileDialog.getOpenFileName(window, title, field.text(), filter_)
        if value:
            field.setText(value)
    line.addWidget(button('Browse…', visit))
    return line
