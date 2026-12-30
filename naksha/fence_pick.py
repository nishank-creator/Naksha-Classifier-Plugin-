"""Pick fences in the plan view: hover highlights one, click selects it.

Uses the host's own fence list and highlight painting. A Qt event filter on the
view only takes mouse input that lands on a fence; everything else (pan, zoom)
reaches the view as usual.
"""
import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

EDGE_PIXELS = 12


def fence_shapes(app):
    """Closed host fences as ``(shape, xy)``; same geometry as the host list picker."""
    from gui.lnt_ai_bridge import native_fence_drawings
    result = []
    for drawing in native_fence_drawings(app):
        if drawing.get('type', '').lower() == 'circle' and drawing.get('radius', 0) > 0:
            angles = np.linspace(0, 2 * np.pi, 257)[:-1]
            xy = (np.asarray(drawing['center'][:2], dtype=float)
                  + drawing['radius'] * np.column_stack((np.cos(angles), np.sin(angles))))
            drawing = dict(drawing, coords=[(x, y, 0.0) for x, y in xy])
        else:
            xy = np.asarray(drawing.get('coords', []), dtype=float)
        if xy.ndim == 2 and len(xy) >= 3 and xy.shape[1] >= 2:
            result.append((drawing, xy[:, :2]))
    return result


def fence_at(point, polygons, tolerance):
    """Index of the fence under *point*, or None.

    An outline within *tolerance* wins over an enclosing area; among enclosing
    fences the smallest wins, so a fence inside another can still be picked.
    """
    point = np.asarray(point, dtype=float)[:2]
    best_edge, best_area = None, None
    for index, polygon in enumerate(polygons):
        start = np.asarray(polygon, dtype=float)[:, :2] - point
        end = np.roll(start, -1, axis=0)
        step = end - start
        length = np.maximum((step * step).sum(axis=1), 1e-30)
        t = np.clip(-(start * step).sum(axis=1) / length, 0.0, 1.0)
        distance = float(np.sqrt(((start + t[:, None] * step) ** 2).sum(axis=1)).min())
        if distance <= tolerance and (best_edge is None or distance < best_edge[0]):
            best_edge = distance, index
        crosses = (start[:, 1] > 0) != (end[:, 1] > 0)
        x = start[crosses, 0] - start[crosses, 1] * step[crosses, 0] / step[crosses, 1]
        if np.count_nonzero(x > 0) % 2:
            area = abs(float((start[:, 0] * end[:, 1] - end[:, 0] * start[:, 1]).sum())) / 2
            if best_area is None or area < best_area[0]:
                best_area = area, index
    best = best_edge or best_area
    return None if best is None else best[1]


class FencePicker(QObject):
    """Hover/click selection session. Emits ``done`` with polygons, or None."""

    done = Signal(object)

    def __init__(self, app, parent=None):
        super().__init__(parent)
        from gui.native_draw import get_native_draw
        self.app = app
        view = getattr(app, '_lnt_main_view', None)
        if view is None or getattr(view, 'native', None) is None:
            raise ValueError('Open a LAS/LAZ point cloud first.')
        if not getattr(view, 'mode_2d', False):
            raise ValueError('Switch to the top (plan) view to pick fences.')
        self.view = view
        self.widget = getattr(getattr(view, 'owner', None), 'vulkan_widget', None)
        self.fences = fence_shapes(app)
        if not self.fences:
            raise ValueError('Draw a closed fence around the area first.')
        self.draw = get_native_draw(app, create=True, allow_snt=True)
        if self.widget is None or self.draw is None:
            raise ValueError('The plan view is not ready for picking.')
        self.selected = set()
        self.hovered = None
        self.active = False
        self.panel = None

    def start(self):
        panel = self.panel = QDialog(self.app)
        panel.setWindowTitle('Pick fences')
        panel.setWindowFlag(Qt.Tool, True)
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel('Hover over a fence to highlight it, click to select or unselect.\n'
                                'Right-click or Enter: done. Esc: cancel.'))
        self.count = QLabel()
        layout.addWidget(self.count)
        row = QHBoxLayout()
        ok, cancel = QPushButton('Done'), QPushButton('Cancel')
        ok.setAutoDefault(False)
        cancel.setAutoDefault(False)
        ok.clicked.connect(lambda: self.finish(True))
        cancel.clicked.connect(lambda: self.finish(False))
        row.addStretch()
        row.addWidget(ok)
        row.addWidget(cancel)
        layout.addLayout(row)
        panel.rejected.connect(lambda: self.finish(False))
        self.active = True
        self.widget.installEventFilter(self)
        self.widget.setMouseTracking(True)
        self._count()
        panel.show()
        self.widget.setFocus()

    def finish(self, accept):
        if not self.active:
            return
        self.active = False
        polygons = [self.fences[i][1] for i in sorted(self.selected)] if accept else None
        try:
            self.widget.removeEventFilter(self)
            from gui.native_fence_selection import clear_native_fence_highlights
            self.draw.set_classification_fence_hover(self, None)
            clear_native_fence_highlights(self)
        finally:
            self.panel.close()
            self.panel.deleteLater()
            self.done.emit(polygons or None)

    def _count(self):
        self.count.setText(f'{len(self.selected)} of {len(self.fences)} fences selected')

    def _under(self, position):
        ratio = self.widget.devicePixelRatioF()
        x, y = position.x() * ratio, position.y() * ratio
        native = self.view.native
        world = native.screen_to_world(x, y)
        beside = native.screen_to_world(x + EDGE_PIXELS * ratio, y)
        if world is None or beside is None:
            return None
        tolerance = float(np.hypot(beside[0] - world[0], beside[1] - world[1]))
        return fence_at(world, [xy for _, xy in self.fences], tolerance)

    def _hover(self, index):
        if index != self.hovered:
            self.hovered = index
            self.draw.set_classification_fence_hover(
                self, None if index is None else self.fences[index][0])

    def _toggle(self, index):
        self.selected ^= {index}
        self.draw.set_classification_fence_highlights(
            self, [self.fences[i][0] for i in sorted(self.selected)], preview=True)
        self._count()

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        if not self.active or getattr(self.view, 'native', None) is None:
            return False
        kind = event.type()
        if kind == QEvent.MouseMove:
            if event.buttons() == Qt.NoButton:
                self._hover(self._under(event.position()))
        elif kind == QEvent.Leave:
            self._hover(None)
        elif kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            if event.button() == Qt.RightButton:
                return True
            if event.button() == Qt.LeftButton:
                index = self._under(event.position())
                if index is not None:
                    self._toggle(index)
                    return True
        elif kind == QEvent.MouseButtonRelease:
            if event.button() == Qt.RightButton:
                self.finish(True)
                return True
        elif kind == QEvent.KeyPress and event.key() in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            self.finish(event.key() != Qt.Key_Escape)
            return True
        return False
