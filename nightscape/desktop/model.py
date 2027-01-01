from pathlib import Path

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt


class FrameModel(QAbstractTableModel):
    headers = ('Use', 'Frame', 'Role', 'Review')

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner

    @property
    def frames(self):
        return self.owner.project.frames

    def refresh(self):
        self.beginResetModel()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.frames)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def data(self, index, role):
        if not index.isValid() or index.row() >= len(self.frames):
            return None
        frame = self.frames[index.row()]
        column = index.column()
        report = self.owner.masters.report.get('quality', {}).get(frame.id, {}) if self.owner.masters else {}
        if role == Qt.ItemDataRole.DecorationRole and column == 1:
            return self.owner.thumbnails.get(frame.id)
        if role == Qt.ItemDataRole.CheckStateRole and column == 0:
            return Qt.CheckState.Checked if frame.included else Qt.CheckState.Unchecked
        name = frame.metadata.get('source_name', Path(frame.path).name)
        if role == Qt.ItemDataRole.ToolTipRole:
            review = ', '.join(report.get('review', [])) or ('No flags' if report else 'Assessment runs during stacking')
            return f'{name}\n{frame.role.value}\n{review}'
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if column == 1:
            marker = []
            if frame.id == self.owner.project.recipe.sky_reference:
                marker.append('S')
            if frame.id == self.owner.project.recipe.ground_reference:
                marker.append('F')
            return name.removesuffix(Path(name).suffix) + (' [' + '/'.join(marker) + ']' if marker else '')
        if column == 2:
            return 'Sky + terrain' if frame.role.value == 'Sky and foreground' else frame.role.value
        if column == 3 and report:
            return 'Review' if report.get('review') else str(report['stars'])
        return None

    def setData(self, index, value, role):
        if index.isValid() and index.column() == 0 and role == Qt.ItemDataRole.CheckStateRole:
            frame = self.frames[index.row()]
            enabled = value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value)
            if enabled != frame.included:
                self.owner.record('Include frame' if enabled else 'Exclude frame')
                frame.included = enabled
                self.owner.invalidate()
                self.dataChanged.emit(index, index, [role])
            return True
        return False
