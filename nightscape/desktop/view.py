"""CPU image viewport with explicit decoded-pixel brush coordinates."""
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from nightscape.engine.color import convert, proof_preview
from nightscape.engine.core import srgb_encode


def display_image(image, stretch=0., profile=None, clipping=False, exposure_gain=1., *, proof=None):
    rgb = np.where(image.valid[..., None], image.rgb, 0)
    if exposure_gain != 1:
        rgb *= exposure_gain
    gamut = None
    if proof is not None:
        encoded, gamut = proof_preview(rgb, proof, profile)
    else:
        if stretch:
            rgb = np.arcsinh(stretch * rgb) / np.arcsinh(stretch)
        encoded = convert(rgb, 'linear', profile) if profile else srgb_encode(rgb)
    rgba = np.empty((*image.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.rint(np.clip(encoded, 0, 1) * 255)
    if clipping:
        high = image.valid & (image.rgb > 1).any(axis=2)
        low = image.valid & (image.rgb < 0).any(axis=2) & ~high
        rgba[high, :3] = [245, 115, 41]
        rgba[low, :3] = [62, 135, 239]
    if gamut is not None:
        rgba[gamut & image.valid, :3] = [235, 57, 206]
    rgba[..., 3] = image.valid.astype(np.uint8) * 255
    height, width = image.shape
    return QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()


def overlay_image(selection, opacity, overlay):
    rgba = np.zeros((*selection.sky.shape, 4), dtype=np.uint8)
    uncertain = overlay == 'Uncertain edge'
    rgba[..., :3] = [255, 126, 50] if uncertain else [59, 147, 255]
    if overlay == 'Blend alpha':
        for top in range(0, selection.sky.shape[0], 192):
            rows = slice(top, top+192)
            rgba[rows, :, 3] = np.rint(selection.alpha[rows] * (255 * opacity))
    else:
        mask = selection.uncertain if uncertain else selection.sky
        np.multiply(mask, np.uint8(round(255 * opacity)), out=rgba[..., 3])
    h, w = selection.sky.shape
    return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()


def trail_overlay(shape, labels, residual, opacity):
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    strength = round(255*opacity)
    if residual is not None:
        rgba[..., :3] = (255, 181, 68)
        for top in range(0, shape[0], 192):
            rows = slice(top, top+192)
            rgba[rows, :, 3] = np.rint(residual[rows]*strength)
    if labels is not None:
        rgba[labels > 0] = (78, 232, 164, strength)
        rgba[labels < 0] = (255, 95, 168, strength)
    height, width = shape
    return QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()


class Viewport(QWidget):
    stroke = pyqtSignal(list, float, str)
    picked = pyqtSignal(float, float)
    scale_changed = pyqtSignal(str)
    full_resolution_requested = pyqtSignal()
    files_dropped = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.photo = QImage()
        self.before = QImage()
        self.overlay = QImage()
        self.layout_shape = None
        self.mode = 'Pan'
        self.compare = False
        self.wipe = .5
        self.radius = 22.
        self.factor = None
        self.pan = QPointF()
        self.last = None
        self.cursor_position = None
        self.points = []
        self.drag = ''
        self.space = False
        self.markers = []
        self.stellar_markers = []
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName('Image viewport. Zoom with the mouse wheel. Hold Space to pan.')
        self.setMinimumSize(240, 220)

    def set_photo(self, image, before=None, reset=False, layout_shape=None):
        shape = layout_shape if layout_shape else (image.height(), image.width())
        if reset or shape != self.layout_shape:
            self.pan = QPointF()
            self.factor = None
        self.photo = image
        self.layout_shape = shape
        self.before = before if before is not None else QImage()
        self.overlay = QImage()
        self.changed()

    def set_mode(self, mode):
        self.mode = mode
        self.points.clear()
        if mode not in ('Include star', 'Exclude star', 'Reset star'):
            self.stellar_markers = []
        self.setCursor(Qt.CursorShape.OpenHandCursor if mode == 'Pan' else Qt.CursorShape.CrossCursor)
        self.update()

    def scale(self):
        if self.photo.isNull():
            return 1.
        height, width = self.layout_shape
        return self.factor or max(.001, min((self.width()-28)/width, (self.height()-28)/height, 1.35))

    def photo_rect(self):
        scale = self.scale()
        shape = self.layout_shape or (0, 0)
        height, width = shape[0]*scale, shape[1]*scale
        return QRectF((self.width()-width)/2 + self.pan.x(), (self.height()-height)/2 + self.pan.y(), width, height)

    def image_point(self, location):
        rect = self.photo_rect()
        return (location.x()-rect.left())/self.scale()-.5, (location.y()-rect.top())/self.scale()-.5

    def client_point(self, x, y):
        rect = self.photo_rect()
        return QPointF(rect.left() + (x+.5) * self.scale(), rect.top() + (y+.5) * self.scale())

    def fit(self):
        self.factor = None
        self.pan = QPointF()
        self.changed()

    def actual(self):
        self.factor = 1. / self.devicePixelRatioF()
        self.pan = QPointF()
        self.changed()
        self.request_full_if_needed()

    def request_full_if_needed(self):
        if (self.layout_shape and self.photo.width() != self.layout_shape[1] and
                self.scale()*self.layout_shape[1] > self.photo.width()*.94):
            self.full_resolution_requested.emit()

    def changed(self):
        self.scale_changed.emit(f'{round(self.scale() * self.devicePixelRatioF() * 100)}%')
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#141618') if self.palette().window().color().lightness() < 100 else QColor('#d9dcdd'))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, bool(self.scale() < 2.))
        if self.photo.isNull():
            painter.setPen(self.palette().text().color())
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Drop photos or a folder to begin')
            return
        rect = self.photo_rect()
        painter.fillRect(rect, QColor('#25282b'))
        painter.drawImage(rect, self.photo)
        if self.compare and not self.before.isNull():
            cut = rect.left() + rect.width() * self.wipe
            painter.save()
            painter.setClipRect(QRectF(rect.left(), rect.top(), rect.width()*self.wipe, rect.height()))
            painter.drawImage(rect, self.before)
            painter.restore()
            painter.setPen(QPen(QColor('#f2e9dc'), 1))
            painter.drawLine(QPointF(cut, rect.top()), QPointF(cut, rect.bottom()))
        if not self.overlay.isNull():
            painter.drawImage(rect, self.overlay)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor('#efbc71'), 2))
        for x, y in self.markers:
            point = self.client_point(x, y)
            painter.drawEllipse(point, 4, 4)
            painter.drawLine(point - QPointF(6, 0), point + QPointF(6, 0))
            painter.drawLine(point - QPointF(0, 6), point + QPointF(0, 6))
        for x, y, included in self.stellar_markers:
            point = self.client_point(x, y)
            painter.setPen(QPen(QColor('#77dbb0' if included else '#ff796d'), 1.7))
            painter.drawEllipse(point, 6, 6)
            if not included:
                painter.drawLine(point - QPointF(4, 4), point + QPointF(4, 4))
        if self.points:
            color = '#63a9f3' if self.mode.startswith('Sky') else '#f0b565'
            painter.setPen(QPen(QColor(color), 1.5))
            screen = [self.client_point(*point) for point in self.points]
            for a, b in zip(screen, screen[1:]):
                painter.drawLine(a, b)
            if self.mode.endswith('polygon') and self.cursor_position:
                painter.drawLine(screen[-1], self.cursor_position)
        if self.cursor_position and self.mode in ('Sky brush', 'Foreground brush', 'Erase correction', 'Focus source',
                                                  'Motion protection', 'Edit brush', 'Erase edit brush',
                                                  'Keep transient', 'Reject trail', 'Erase trail marks'):
            painter.setPen(QPen(QColor('#f6eee2'), 1.))
            painter.drawEllipse(self.cursor_position, self.radius * self.scale(), self.radius * self.scale())

    def wheelEvent(self, event):
        if self.photo.isNull():
            return
        position = event.position()
        x, y = self.image_point(position)
        self.factor = min(12., max(.025, self.scale() * 1.18**(event.angleDelta().y()/120)))
        self.pan += position - self.client_point(x, y)
        self.changed()
        self.request_full_if_needed()
        event.accept()

    def mousePressEvent(self, event):
        if self.photo.isNull():
            return
        point = event.position()
        self.setFocus()
        if event.button() == Qt.MouseButton.MiddleButton or self.space or self.mode == 'Pan' and not self.compare:
            self.drag, self.last = 'pan', point
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.compare:
            self.drag = 'wipe'
            self.set_wipe(point)
        elif self.photo_rect().contains(point) and event.button() == Qt.MouseButton.LeftButton:
            if self.mode in ('Gradient sample', 'Neutral sample', 'RGB continuum sample',
                             'Include star', 'Exclude star', 'Reset star'):
                self.picked.emit(*self.image_point(point))
            elif self.mode == 'Pan':
                return
            elif self.mode.endswith('polygon'):
                self.points.append(self.image_point(point))
            else:
                self.points = [self.image_point(point)]
                self.drag = 'brush'
        self.update()

    def mouseMoveEvent(self, event):
        point = event.position()
        self.cursor_position = point if self.photo_rect().contains(point) else None
        if self.drag == 'pan':
            self.pan += point - self.last
            self.last = point
        elif self.drag == 'wipe':
            self.set_wipe(point)
        elif self.drag == 'brush' and self.cursor_position:
            position = self.image_point(point)
            if math.dist(position, self.points[-1]) >= max(1, self.radius*.18):
                self.points.append(position)
        self.update()

    def set_wipe(self, point):
        rect = self.photo_rect()
        self.wipe = min(1., max(0., (point.x() - rect.left()) / max(1., rect.width())))

    def mouseReleaseEvent(self, event):
        if self.drag == 'brush' and self.points:
            self.stroke.emit([list(point) for point in self.points], self.radius, self.mode)
            self.points.clear()
        self.drag = ''
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.mode == 'Pan' else Qt.CursorShape.CrossCursor)
        self.update()

    def finish_polygon(self):
        if self.mode.endswith('polygon') and len(self.points) >= 3:
            self.stroke.emit([list(point) for point in self.points], self.radius, self.mode)
            self.points.clear()
            self.update()

    def mouseDoubleClickEvent(self, _event):
        self.finish_polygon()

    def leaveEvent(self, _event):
        self.cursor_position = None
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space = True
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polygon()
        elif event.key() == Qt.Key.Key_Escape:
            self.points.clear()
            self.update()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space = False
        else:
            super().keyReleaseEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.files_dropped.emit([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()


class Histogram(QWidget):
    def __init__(self, image):
        super().__init__()
        self.setMinimumHeight(96)
        self.setAccessibleName('Histogram of valid RGB samples between zero and one')
        self.counts = []
        if image is not None:
            step = max(1, max(image.shape)//800)
            coverage = image.valid[::step, ::step]
            rgb = image.rgb[::step, ::step][coverage]
            for channel in range(3):
                counts, _ = np.histogram(rgb[:, channel], range=(0, 1), bins=100)
                self.counts.append(np.log1p(counts))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base().color())
        if not self.counts:
            painter.setPen(self.palette().text().color())
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Render a product to see its histogram')
            return
        maximum = max(1., max(values.max() for values in self.counts))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for counts, color in zip(self.counts, ('#f7877f', '#87d7ab', '#80adf0')):
            painter.setPen(QPen(QColor(color), 1.4))
            points = [QPointF(index*self.width()/100, self.height()-4-value/maximum*(self.height()-10))
                      for index, value in enumerate(counts)]
            for a, b in zip(points, points[1:]):
                painter.drawLine(a, b)
