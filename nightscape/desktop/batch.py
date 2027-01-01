"""Native desktop queue for saved Nightscape projects."""
from pathlib import Path
from queue import Empty, SimpleQueue

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHeaderView, QHBoxLayout,
                             QLabel, QLineEdit, QProgressBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from nightscape.engine.batch import (PHOTO_PRODUCTS, PRODUCTS, BatchOptions, BatchSetup, plan_batch, read_batch_setup,
                                    run_batch, save_batch_setup)

from .window import ICC_INTENTS, button, combo, form, number


class BatchExportDialog(QDialog):
    def __init__(self, window):
        super().__init__(window, windowTitle='Batch export')
        self.owner = window
        self.project_paths = []
        self.preset_paths = []
        self.events = SimpleQueue()
        self.running = False
        self.resize(900, 620)
        layout = QVBoxLayout(self)
        self.inputs = QWidget()
        controls = QVBoxLayout(self.inputs)
        controls.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        actions.addWidget(button('Add project…', self.add_project))
        actions.addWidget(button('Add projects from folder…', self.add_folder))
        current = button('Add open project', self.add_current)
        current.setEnabled(bool(window.project.root))
        actions.addWidget(current)
        actions.addStretch()
        actions.addWidget(button('Move up', lambda: self.move(-1)))
        actions.addWidget(button('Move down', lambda: self.move(1)))
        actions.addWidget(button('Remove', self.remove))
        controls.addLayout(actions)
        layout.addWidget(self.inputs)

        self.table = QTableWidget(0, 3)
        self.table.setAccessibleName('Batch projects, export paths and status')
        self.table.setHorizontalHeaderLabels(['Project', 'Output', 'Status'])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        for index in (0, 1):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(self.show_selected_details)
        layout.addWidget(self.table, 1)
        self.details = QLabel(wordWrap=True)
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setAccessibleName('Selected batch project detail')
        self.details.hide()
        layout.addWidget(self.details)

        self.settings = QWidget()
        fields = form()
        self.settings.setLayout(fields)
        self.output = QLineEdit()
        self.output.setAccessibleName('Batch output directory')
        destination = QHBoxLayout()
        destination.addWidget(self.output)
        destination.addWidget(button('Browse…', self.browse_directory))
        fields.addRow('Output directory', destination)
        self.product = combo([(item.replace('-', ' ').capitalize(), item) for item in PRODUCTS])
        self.format = combo([('16-bit TIFF', 'tiff16'), ('32-bit float TIFF', 'tiff32'), ('32-bit FITS', 'fits'),
                             ('JPEG', 'jpeg'), ('PNG', 'png')])
        formats = QHBoxLayout()
        formats.addWidget(self.product, 1)
        formats.addWidget(self.format, 1)
        self.product.setAccessibleName('Batch export product')
        self.format.setAccessibleName('Batch export format')
        fields.addRow('Product and format', formats)

        self.icc_path = QLineEdit(readOnly=True)
        self.icc_path.setAccessibleName('Batch output ICC profile')
        self.intent = combo(ICC_INTENTS)
        window.set_combo(self.intent, 'relative')
        self.intent.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.intent.setAccessibleName('Batch rendering intent')
        icc = QHBoxLayout()
        icc.addWidget(self.icc_path, 1)
        self.choose_icc = button('Browse…', self.browse_icc)
        self.clear_icc = button('Clear', self.icc_path.clear)
        icc.addWidget(self.choose_icc)
        icc.addWidget(self.clear_icc)
        icc.addWidget(self.intent)
        fields.addRow('TIFF output ICC', icc)
        self.sharpen = number(0., 100., 5., lambda _: None)
        self.sharpen.setSuffix(' %')
        fields.addRow('Output sharpening', self.sharpen)

        presets = QHBoxLayout()
        self.preset_label = QLabel('Project settings', textFormat=Qt.TextFormat.PlainText)
        presets.addWidget(self.preset_label, 1)
        presets.addWidget(button('Choose presets…', self.browse_presets))
        presets.addWidget(button('Clear', self.clear_presets))
        fields.addRow('Finishing presets', presets)
        self.recover = QCheckBox('Use a newer valid autosave when available')
        fields.addRow(self.recover)
        self.private = QCheckBox('Omit capture details')
        self.private.setToolTip('Use numbered filenames and minimal receipts. Omit FITS sky coordinates.')
        fields.addRow(self.private)
        layout.addWidget(self.settings)

        self.progress = QProgressBar(minimum=0, maximum=100, value=0)
        self.progress.setAccessibleName('Batch export progress')
        self.progress.hide()
        layout.addWidget(self.progress)
        self.summary = QLabel('Each project uses its saved recipe and writes an image and receipt in the output directory.',
                              wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        buttons = QHBoxLayout()
        self.open_button = button('Open setup…', self.open_setup)
        self.save_button = button('Save setup…', self.save_setup)
        for item in (self.open_button, self.save_button):
            buttons.addWidget(item)
        buttons.addStretch()
        self.cancel_button = button('Cancel batch', self.cancel_batch)
        self.cancel_button.hide()
        self.close_button = button('Close', self.reject)
        self.run_button = button('Run batch', self.start, True)
        for item in (self.cancel_button, self.close_button, self.run_button):
            buttons.addWidget(item)
        layout.addLayout(buttons)
        self.output.textChanged.connect(self.preview)
        self.format.currentIndexChanged.connect(self.preview)
        self.product.currentIndexChanged.connect(self.preview)
        self.private.toggled.connect(self.preview)
        self.icc_path.textChanged.connect(self.update_controls)
        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self.poll)
        self.preview()

    def add_paths(self, paths):
        self.project_paths = list(dict.fromkeys((*self.project_paths, *(Path(path).resolve() for path in paths))))
        self.preview()

    def add_current(self):
        if self.owner.project.root:
            self.add_paths([self.owner.project.root])

    def add_project(self):
        selected = QFileDialog.getExistingDirectory(self, 'Choose a saved Nightscape project')
        if selected:
            path = Path(selected)
            if not (path / 'project.json').is_file():
                self.summary.setText(f'{path.name} contains no saved Nightscape project.')
                return
            self.add_paths([path])

    def add_folder(self):
        selected = QFileDialog.getExistingDirectory(self, 'Choose a folder of Nightscape projects')
        if selected:
            try:
                projects = [path for path in sorted(Path(selected).iterdir())
                            if (path / 'project.json').is_file()]
            except OSError as exc:
                self.summary.setText(str(exc))
                return
            if not projects:
                self.summary.setText('The selected folder has no saved Nightscape project folders.')
                return
            self.add_paths(projects)

    def move(self, offset):
        row = self.table.currentRow()
        if row >= 0 and 0 <= row+offset < len(self.project_paths):
            self.project_paths[row], self.project_paths[row+offset] = self.project_paths[row+offset], self.project_paths[row]
            self.preview()
            self.table.selectRow(row+offset)

    def remove(self):
        row = self.table.currentRow()
        if row >= 0:
            self.project_paths.pop(row)
            self.preview()

    def browse_directory(self):
        folder = QFileDialog.getExistingDirectory(self, 'Choose the batch output directory', self.output.text())
        if folder:
            self.output.setText(folder)

    def browse_icc(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose an RGB output profile', '', 'ICC profiles (*.icc *.icm)')
        if path:
            self.icc_path.setText(path)

    def browse_presets(self):
        files, _ = QFileDialog.getOpenFileNames(self, 'Choose scoped finishing presets', '', 'Nightscape presets (*.json)')
        if files:
            self.preset_paths = [Path(file) for file in files]
            self.show_presets()

    def clear_presets(self):
        self.preset_paths.clear()
        self.show_presets()

    def show_presets(self):
        count = len(self.preset_paths)
        description = ('Project settings' if not count else self.preset_paths[0].name[:48]
                       if count == 1 else f'{count} scoped presets')
        self.preset_label.setText(description)
        self.preset_label.setToolTip('\n'.join(map(str, self.preset_paths)))

    def current_setup(self):
        icc = Path(self.icc_path.text()) if self.icc_path.isEnabled() and self.icc_path.text() else None
        return BatchSetup(
            projects=tuple(self.project_paths), directory=Path(self.output.text().strip()).expanduser(),
            product=self.product.currentData(), format=self.format.currentData(), presets=tuple(self.preset_paths),
            recover=self.recover.isChecked(), output_icc=icc, intent=self.intent.currentData() if icc else 'relative',
            sharpen=self.sharpen.value()/100 if self.sharpen.isEnabled() else 0., private=self.private.isChecked(),
        )

    def save_setup(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Save batch setup', 'Nightscape batch.json', 'Batch setup (*.json)')
        if path:
            try:
                save_batch_setup(path, self.current_setup())
            except (OSError, ValueError, RuntimeError) as exc:
                self.summary.setText(str(exc))
            else:
                self.summary.setText(f'Saved {Path(path).name}.')

    def open_setup(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open batch setup', '', 'Batch setup (*.json)')
        if not path:
            return
        try:
            setup = read_batch_setup(path)
        except (OSError, RuntimeError) as exc:
            self.summary.setText(str(exc))
            return
        self.project_paths = list(dict.fromkeys(setup.projects))
        self.preset_paths = list(setup.presets)
        self.output.setText(str(setup.directory))
        self.owner.set_combo(self.product, setup.product)
        self.owner.set_combo(self.format, setup.format)
        self.owner.set_combo(self.intent, setup.intent)
        self.icc_path.setText(str(setup.output_icc) if setup.output_icc else '')
        self.sharpen.setValue(setup.sharpen*100)
        self.recover.setChecked(setup.recover)
        self.private.setChecked(setup.private)
        self.show_presets()
        self.preview()
        self.summary.setText(f'Opened {Path(path).name}.')

    def update_controls(self):
        custom = self.format.currentData() == 'tiff16' and self.product.currentData() in PHOTO_PRODUCTS
        for widget in (self.icc_path, self.choose_icc, self.clear_icc):
            widget.setEnabled(custom)
        self.intent.setEnabled(custom and bool(self.icc_path.text()))
        self.sharpen.setEnabled(self.product.currentData() in PHOTO_PRODUCTS and self.format.currentData() not in {'tiff32', 'fits'})
        ready = not self.running and bool(self.project_paths and self.output.text().strip())
        self.run_button.setEnabled(ready)
        self.save_button.setEnabled(ready)
        self.open_button.setEnabled(not self.running)

    def preview(self):
        self.table.setRowCount(0)
        self.details.hide()
        if self.project_paths:
            options = BatchOptions(product=self.product.currentData(), format=self.format.currentData(),
                                   private=self.private.isChecked())
            try:
                plan = plan_batch(self.project_paths, Path(self.output.text().strip() or '.').expanduser(), options)
            except (OSError, ValueError, RuntimeError) as exc:
                self.summary.setText(str(exc))
                self.run_button.setEnabled(False)
                self.save_button.setEnabled(False)
                return
            for index, item in enumerate(plan.items):
                self.table.insertRow(index)
                for column, label, tooltip in [(0, item.project.name, str(item.project)),
                                                (1, item.image.name, str(item.image)), (2, 'Ready', '')]:
                    cell = QTableWidgetItem(label)
                    cell.setToolTip(tooltip)
                    self.table.setItem(index, column, cell)
        self.update_controls()

    def start(self):
        if self.running:
            return
        try:
            plan = self.current_setup().prepare()
        except (OSError, ValueError, RuntimeError) as exc:
            self.summary.setText(str(exc))
            return

        def task(job):
            try:
                return run_batch(plan, job, lambda index, record: self.events.put((index, record))), None
            except Exception as exc:
                return None, str(exc)

        if self.owner.start_job('Starting batch export', task, self.finished_run):
            self.preview()
            self.set_running(True)
            self.summary.setText(f'Exporting {len(plan.items)} projects.')
            self.progress.setValue(0)
            self.timer.start()

    def set_running(self, running):
        self.running = running
        self.inputs.setEnabled(not running)
        self.settings.setEnabled(not running)
        self.close_button.setEnabled(not running)
        self.cancel_button.setVisible(running)
        self.progress.setVisible(running)
        self.update_controls()

    def cancel_batch(self):
        if self.running:
            self.owner.cancel()
            self.summary.setText('Cancel requested. Completed exports are kept.')

    def reject(self):
        if self.running:
            self.cancel_batch()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.running:
            self.cancel_batch()
            event.ignore()
        else:
            super().closeEvent(event)

    def update_row(self, index, record):
        cell = self.table.item(index, 2)
        if cell is not None:
            cell.setText(record['status'].capitalize())
            cell.setToolTip(record.get('message') or record.get('warning') or record.get('receipt', ''))

    def show_selected_details(self):
        cell = self.table.item(self.table.currentRow(), 2)
        text = cell.toolTip() if cell is not None else ''
        self.details.setText(text)
        self.details.setVisible(bool(text))

    def poll(self):
        while True:
            try:
                index, record = self.events.get_nowait()
            except Empty:
                break
            self.update_row(index, record)
        self.show_selected_details()
        self.progress.setValue(self.owner.progress.value())

    def finished_run(self, result):
        report, error = result
        self.poll()
        self.timer.stop()
        self.set_running(False)
        if error is not None:
            self.summary.setText(error)
            return
        counts = report['counts']
        summary = ' · '.join(f'{count} {status}' for status, count in counts.items())
        warnings = sum(bool(item.get('warning')) for item in report['items'])
        if warnings:
            summary += f' · {warnings} receipt warnings'
        warning = report.get('manifest_warning')
        message = f'Batch report could not be updated · {warning}' if warning else report['manifest']
        self.summary.setText(f'{summary}\n{message}')
