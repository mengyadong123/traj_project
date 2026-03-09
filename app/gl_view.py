from PySide6 import QtCore
import pyqtgraph.opengl as gl


class GLViewWidgetEx(gl.GLViewWidget):
    def __init__(self, parent=None, orbit_scale=0.6, pan_scale=0.002):
        super().__init__(parent=parent)
        self._dragging = False
        self._last_pos = None
        self._press_pos = None
        self._moved = False
        self._mode = None
        self._drag_threshold = 4
        self.orbit_scale = orbit_scale
        self.pan_scale = pan_scale
        self.on_after_move = None

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = True
            self._mode = "orbit"
            self._last_pos = event.position().toPoint()
            self._press_pos = self._last_pos
            self._moved = False
            return
        if event.button() == QtCore.Qt.RightButton:
            self._dragging = True
            self._mode = "pan"
            self._last_pos = event.position().toPoint()
            self._press_pos = self._last_pos
            self._moved = False
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and self._last_pos is not None:
            pos = event.position().toPoint()
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if self._press_pos is not None:
                if (abs(pos.x() - self._press_pos.x()) >= self._drag_threshold or
                        abs(pos.y() - self._press_pos.y()) >= self._drag_threshold):
                    self._moved = True
            self._last_pos = pos
            if self._mode == "orbit":
                self.orbit(-dx * self.orbit_scale, dy * self.orbit_scale)
            elif self._mode == "pan":
                if self._moved:
                    pan_scale = self.opts.get("distance", 10.0) * self.pan_scale
                    self.pan(-dx * pan_scale, dy * pan_scale, 0, relative="view")
            if self.on_after_move:
                self.on_after_move(self)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.RightButton:
            self._dragging = False
            self._mode = None
            self._last_pos = None
            self._press_pos = None
            self._moved = False
            return
        if event.button() == QtCore.Qt.LeftButton:
            self._dragging = False
            self._mode = None
            self._last_pos = None
            self._press_pos = None
            self._moved = False
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.9 if delta > 0 else 1.1
        dist = self.opts.get("distance", 10.0) * factor
        self.setCameraPosition(distance=max(dist, 0.1))
        if self.on_after_move:
            self.on_after_move(self)
