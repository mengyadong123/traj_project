import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from app.widgets.axis_items import FoldedAxisItem

class BezierCurveEditor(pg.PlotWidget):
    pointsChanged = QtCore.Signal()

    def __init__(self, title, x_label, y_label, x_range, y_range, parent=None,
                 lock_min_x_value=None, lock_max_x_value=None,
                 lock_min_y_value=None, enforce_monotonic_x=False,
                 use_folded_axis=False):
        
        self.folded_axis = FoldedAxisItem(orientation='bottom') if use_folded_axis else None
        axis_dict = {'bottom': self.folded_axis} if use_folded_axis else None
        super().__init__(parent=parent, axisItems=axis_dict)
        
        self.setBackground('w')
        self.showGrid(x=True, y=True, alpha=0.2)
        self.setTitle(title)
        self.setLabel('bottom', x_label)
        self.setLabel('left', y_label)
        self.setMenuEnabled(False)
        self.plotItem.setMenuEnabled(False)
        self.plotItem.vb.setMenuEnabled(False)

        self.lock_min_x_value = lock_min_x_value
        self.lock_max_x_value = lock_max_x_value
        self.lock_min_y_value = lock_min_y_value
        self.enforce_monotonic_x = enforce_monotonic_x

        self.default_x_range = x_range
        self.default_y_range = y_range
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range

        if self.lock_min_x_value is not None:
            self.x_min = max(self.x_min, self.lock_min_x_value)
        if self.lock_min_y_value is not None:
            self.y_min = max(self.y_min, self.lock_min_y_value)

        limits = {}
        if self.lock_min_x_value is not None:
            limits['xMin'] = self.lock_min_x_value
        if self.lock_min_y_value is not None:
            limits['yMin'] = self.lock_min_y_value
        if limits:
            self.plotItem.vb.setLimits(**limits)

        self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), yRange=(self.y_min, self.y_max), padding=0.05)
        self.plotItem.vb.setMouseMode(pg.ViewBox.PanMode)

        self.anchors = []
        self.drag_mode = None
        self.drag_idx = None
        self.drag_handle = None

        self.curve_item = pg.PlotDataItem(pen=pg.mkPen(color=(255, 60, 60), width=2))
        self.handle_lines = pg.PlotDataItem(pen=pg.mkPen(color=(80, 80, 80), width=1))
        self.anchor_scatter = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 80, 80), pen=pg.mkPen(200, 50, 50))
        self.handle_scatter = pg.ScatterPlotItem(size=6, brush=pg.mkBrush(80, 120, 255), pen=pg.mkPen(30, 90, 200))
        self.addItem(self.curve_item)
        self.addItem(self.handle_lines)
        self.addItem(self.anchor_scatter)
        self.addItem(self.handle_scatter)

        self.pick_radius_px = 8
        self._bg_red = None
        self._bg_green = None
        self._boundary_labels = []

    def enforce_endpoints(self, min_x, max_x):
        if len(self.anchors) < 2:
            return
        
        a_first = self.anchors[0]
        dx_first = min_x - a_first["pos"][0]
        a_first["pos"][0] = min_x
        a_first["handle_in"][0] += dx_first
        a_first["handle_out"][0] += dx_first
        a_first["lock_x"] = min_x
        a_first["locked"] = True
        
        a_last = self.anchors[-1]
        dx_last = max_x - a_last["pos"][0]
        a_last["pos"][0] = max_x
        a_last["handle_in"][0] += dx_last
        a_last["handle_out"][0] += dx_last
        a_last["lock_x"] = max_x
        a_last["locked"] = True
        
        for i in range(1, len(self.anchors)-1):
            self.anchors[i]["lock_x"] = None
            self.anchors[i]["locked"] = False
            
        self._update_plot()

    def _neighbor_x_limits(self, idx):
        eps = 1e-4
        left = self.x_min
        right = self.x_max
        if idx > 0:
            left = self.anchors[idx - 1]["pos"][0] + eps
        if idx < len(self.anchors) - 1:
            right = self.anchors[idx + 1]["pos"][0] - eps
        return left, right

    def _handle_x_limits(self, idx, handle_name):
        if handle_name == "handle_in":
            if idx == 0:
                return self.anchors[idx]["pos"][0], self.anchors[idx]["pos"][0]
            return self.anchors[idx - 1]["pos"][0], self.anchors[idx]["pos"][0]
        if handle_name == "handle_out":
            if idx == len(self.anchors) - 1:
                return self.anchors[idx]["pos"][0], self.anchors[idx]["pos"][0]
            return self.anchors[idx]["pos"][0], self.anchors[idx + 1]["pos"][0]
        return self.x_min, self.x_max

    def _add_boundary_label(self, x_val, label_text, color=(80, 80, 80)):
        text = pg.TextItem(text=label_text, color=color, anchor=(0.5, 1.0))
        text.setPos(x_val, self.y_min)
        self.addItem(text)
        self._boundary_labels.append((text, x_val))

    def _clear_boundary_labels(self):
        for text, _ in self._boundary_labels:
            self.removeItem(text)
        self._boundary_labels = []

    def update_boundary_labels(self, red_region, green_region, max_ratio=1.0):
        self._clear_boundary_labels()
        if red_region is not None and green_region is not None:
            mid_x = red_region[1]
            end_x = green_region[1]
            self._add_boundary_label(mid_x, f"过冲极点:{max_ratio:.2f}", color=(200, 60, 60))
            self._add_boundary_label(end_x, f"落点:1.00", color=(60, 160, 60))

    def set_ranges(self, x_range, y_range):
        x0, x1 = x_range
        y0, y1 = y_range
        if self.lock_min_x_value is not None:
            x0 = max(x0, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            x1 = min(x1, self.lock_max_x_value)
        if self.lock_min_y_value is not None:
            y0 = max(y0, self.lock_min_y_value)
        self.x_min, self.x_max = x0, x1
        self.y_min, self.y_max = y0, y1
        self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), yRange=(self.y_min, self.y_max), padding=0.05)

    def update_bounds(self, x_range, y_range, keep_view=True):
        x0, x1 = x_range
        y0, y1 = y_range
        if self.lock_min_x_value is not None:
            x0 = max(x0, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            x1 = min(x1, self.lock_max_x_value)
        if self.lock_min_y_value is not None:
            y0 = max(y0, self.lock_min_y_value)
        self.x_min, self.x_max = x0, x1
        self.y_min, self.y_max = y0, y1
        self.default_x_range = (self.x_min, self.x_max)

        if not keep_view:
            self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), yRange=(self.y_min, self.y_max), padding=0.05)
            return

        cur_x, cur_y = self.plotItem.vb.viewRange()
        new_x0 = max(cur_x[0], self.x_min)
        new_x1 = min(cur_x[1], self.x_max)
        new_y0 = max(cur_y[0], self.y_min)
        new_y1 = min(cur_y[1], self.y_max)

        if new_x0 >= new_x1 or new_y0 >= new_y1:
            self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), yRange=(self.y_min, self.y_max), padding=0.05)
        else:
            self.plotItem.vb.setRange(xRange=(new_x0, new_x1), yRange=(new_y0, new_y1), padding=0.0)

    def reset_view(self):
        if not self.anchors:
            return

        xs = [a["pos"][0] for a in self.anchors]
        ys = [a["pos"][1] for a in self.anchors]
        for a in self.anchors:
            xs.extend([a["handle_in"][0], a["handle_out"][0]])
            ys.extend([a["handle_in"][1], a["handle_out"][1]])

        cx, cy = self.curve_item.getData()
        if cx is not None and len(cx) > 0:
            xs.extend(cx)
            ys.extend(cy)

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        span_x = max_x - min_x
        if span_x < 1e-3:
            span_x = max(self.default_x_range[1] - self.default_x_range[0], 1.0)
            center_x = (min_x + max_x) / 2
            min_x = center_x - span_x / 2
            max_x = center_x + span_x / 2

        span_y = max_y - min_y
        if span_y < 1e-3:
            span_y = max(self.default_y_range[1] - self.default_y_range[0], 10.0)
            center_y = (min_y + max_y) / 2
            min_y = center_y - span_y / 2
            max_y = center_y + span_y / 2

        new_x_range = (min_x - span_x * 0.05, max_x + span_x * 0.05)
        new_y_range = (min_y - span_y * 0.05, max_y + span_y * 0.05)

        if self.lock_min_x_value is not None:
            new_x_range = (max(self.lock_min_x_value, new_x_range[0]), new_x_range[1])
        if self.lock_max_x_value is not None:
            new_x_range = (new_x_range[0], min(self.lock_max_x_value, new_x_range[1]))
        if self.lock_min_y_value is not None:
            new_y_range = (max(self.lock_min_y_value, new_y_range[0]), new_y_range[1])

        self.set_ranges(new_x_range, new_y_range)
        self._update_plot()

    def _auto_expand(self, x, y):
        changed = False
        span_x = max(self.x_max - self.x_min, 1e-6)
        span_y = max(self.y_max - self.y_min, 1e-6)

        if self.lock_min_x_value is None and x < self.x_min:
            self.x_min = x - span_x * 0.1
            changed = True
        if self.lock_max_x_value is None and x > self.x_max:
            self.x_max = x + span_x * 0.1
            changed = True
            
        if self.lock_min_y_value is None and y < self.y_min:
            self.y_min = y - span_y * 0.1
            changed = True
        if y > self.y_max:
            self.y_max = y + span_y * 0.1
            changed = True

        if self.lock_min_x_value is not None:
            self.x_min = max(self.x_min, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            self.x_max = min(self.x_max, self.lock_max_x_value)
        if self.lock_min_y_value is not None:
            self.y_min = max(self.y_min, self.lock_min_y_value)

        if changed:
            self.set_ranges((self.x_min, self.x_max), (self.y_min, self.y_max))

    def set_background_regions(self, red_region=None, green_region=None):
        if self._bg_red is None:
            self._bg_red = pg.LinearRegionItem(orientation='vertical', brush=(255, 0, 0, 60), movable=False)
            self._bg_red.setZValue(-10)
            self.addItem(self._bg_red)
        if self._bg_green is None:
            self._bg_green = pg.LinearRegionItem(orientation='vertical', brush=(0, 255, 0, 60), movable=False)
            self._bg_green.setZValue(-10)
            self.addItem(self._bg_green)

        if red_region is None:
            self._bg_red.setVisible(False)
        else:
            self._bg_red.setRegion(red_region)
            self._bg_red.setVisible(True)

        if green_region is None:
            self._bg_green.setVisible(False)
        else:
            self._bg_green.setRegion(green_region)
            self._bg_green.setVisible(True)

    def trim_anchors_x(self, x_max):
        if not self.anchors:
            return
        keep = []
        for a in self.anchors:
            if a["lock_x"] is not None or a["pos"][0] <= x_max + 1e-6:
                keep.append(a)
        if len(keep) == len(self.anchors):
            return
        self.anchors = keep
        self._auto_handles()
        self._update_plot()

    def max_anchor_x(self):
        if not self.anchors:
            return self.x_min
        return max(a["pos"][0] for a in self.anchors)

    def ensure_anchor_at_x(self, x, y=0.0):
        for a in self.anchors:
            if abs(a["pos"][0] - x) < 1e-3:
                return
        self._insert_anchor(x, y)

    def _clamp_point(self, p):
        x = p[0]
        y = p[1]
        if self.lock_min_x_value is not None:
            x = max(x, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            x = min(x, self.lock_max_x_value)
        x = min(max(x, self.x_min), self.x_max)
        if self.lock_min_y_value is not None:
            y = max(y, self.lock_min_y_value)
        y = min(max(y, self.y_min), self.y_max)
        return np.array([x, y], dtype=float)

    def set_curve_from_points(self, points, lock_ends=False, end_x_fixed=None):
        self.anchors = []
        for x, y in points:
            pos = self._clamp_point(np.array([x, y], dtype=float))
            anchor = {
                "pos": pos,
                "handle_in": pos.copy(),
                "handle_out": pos.copy(),
                "locked": False,
                "lock_x": None,
                "link": False  # 【恢复解耦】蓝色控制点默认不关联，可单独调节
            }
            self.anchors.append(anchor)
        self._auto_handles()

        if lock_ends and self.anchors:
            self.anchors[0]["locked"] = True
            self.anchors[-1]["locked"] = True
            if end_x_fixed is not None:
                self.anchors[0]["lock_x"] = end_x_fixed[0]
                self.anchors[-1]["lock_x"] = end_x_fixed[1]
                self.anchors[0]["pos"][0] = end_x_fixed[0]
                self.anchors[-1]["pos"][0] = end_x_fixed[1]
                self.anchors[0]["handle_in"][0] = end_x_fixed[0]
                self.anchors[0]["handle_out"][0] = end_x_fixed[0]
                self.anchors[-1]["handle_in"][0] = end_x_fixed[1]
                self.anchors[-1]["handle_out"][0] = end_x_fixed[1]
        self._update_plot()

    def _auto_handles(self):
        if len(self.anchors) < 2:
            return
        for i, a in enumerate(self.anchors):
            p = a["pos"]
            if i == 0:
                p_next = self.anchors[i + 1]["pos"]
                v = p_next - p
                a["handle_out"] = self._clamp_point(p + 0.25 * v)
                a["handle_in"] = p.copy()
            elif i == len(self.anchors) - 1:
                p_prev = self.anchors[i - 1]["pos"]
                v = p_prev - p
                a["handle_in"] = self._clamp_point(p + 0.25 * v)
                a["handle_out"] = p.copy()
            else:
                p_prev = self.anchors[i - 1]["pos"]
                p_next = self.anchors[i + 1]["pos"]
                v = p_next - p_prev
                a["handle_in"] = self._clamp_point(p - 0.2 * v)
                a["handle_out"] = self._clamp_point(p + 0.2 * v)

    def sample_curve(self, n=200):
        if len(self.anchors) < 2:
            return np.array([]), np.array([])
        xs = []
        ys = []
        seg_n = max(6, n // (len(self.anchors) - 1))
        for i in range(len(self.anchors) - 1):
            a0 = self.anchors[i]
            a1 = self.anchors[i + 1]
            p0 = a0["pos"]
            p1 = a0["handle_out"]
            p2 = a1["handle_in"]
            p3 = a1["pos"]
            t = np.linspace(0.0, 1.0, seg_n)
            tt = t.reshape(-1, 1)
            b = ((1 - tt) ** 3 * p0 + 3 * (1 - tt) ** 2 * tt * p1 +
                 3 * (1 - tt) * tt ** 2 * p2 + tt ** 3 * p3)
            xs.append(b[:, 0])
            ys.append(b[:, 1])
        return np.concatenate(xs), np.concatenate(ys)

    def _update_plot(self):
        x, y = self.sample_curve(300)
        self.curve_item.setData(x, y)

        anchor_spots = []
        handle_spots = []
        line_x = []
        line_y = []

        for a in self.anchors:
            pos = a["pos"]
            h_in = a["handle_in"]
            h_out = a["handle_out"]
            anchor_spots.append({"pos": (pos[0], pos[1])})
            if not np.allclose(h_in, pos):
                handle_spots.append({"pos": (h_in[0], h_in[1])})
                line_x.extend([pos[0], h_in[0], np.nan])
                line_y.extend([pos[1], h_in[1], np.nan])
            if not np.allclose(h_out, pos):
                handle_spots.append({"pos": (h_out[0], h_out[1])})
                line_x.extend([pos[0], h_out[0], np.nan])
                line_y.extend([pos[1], h_out[1], np.nan])

        self.anchor_scatter.setData(anchor_spots)
        self.handle_scatter.setData(handle_spots)
        self.handle_lines.setData(line_x, line_y)
        self.pointsChanged.emit()

    def _map_mouse_scene(self, event):
        pos = event.position().toPoint()
        return self.mapToScene(pos)

    def _pick_nearest(self, event):
        scene_pos = self._map_mouse_scene(event)
        best = None
        best_d = None

        for i, a in enumerate(self.anchors):
            p = a["pos"]
            scene_p = self.plotItem.vb.mapViewToScene(QtCore.QPointF(p[0], p[1]))
            dx = scene_p.x() - scene_pos.x()
            dy = scene_p.y() - scene_pos.y()
            d = dx * dx + dy * dy
            if best is None or d < best_d:
                best = ("anchor", i)
                best_d = d

            for hname in ("handle_in", "handle_out"):
                hp = a[hname]
                if np.allclose(hp, a["pos"]):
                    continue
                scene_h = self.plotItem.vb.mapViewToScene(QtCore.QPointF(hp[0], hp[1]))
                dx = scene_h.x() - scene_pos.x()
                dy = scene_h.y() - scene_pos.y()
                d = dx * dx + dy * dy
                if best is None or d < best_d:
                    best = ("handle", i, hname)
                    best_d = d

        if best is None or best_d > self.pick_radius_px * self.pick_radius_px:
            return None
        return best

    def _insert_anchor(self, x, y):
        p = self._clamp_point(np.array([x, y], dtype=float))
        if not self.anchors:
            self.anchors.append({
                "pos": p,
                "handle_in": p.copy(),
                "handle_out": p.copy(),
                "locked": False,
                "lock_x": None,
                "link": False
            })
            self._update_plot()
            return

        last_idx = len(self.anchors) - 1
        if self.anchors[last_idx]["lock_x"] is not None and p[0] > self.anchors[last_idx]["pos"][0]:
            idx = last_idx
        else:
            idx = len(self.anchors)
            for i, a in enumerate(self.anchors):
                if p[0] < a["pos"][0]:
                    idx = i
                    break

        anchor = {
            "pos": p,
            "handle_in": p.copy(),
            "handle_out": p.copy(),
            "locked": False,
            "lock_x": None,
            "link": False  # 【恢复解耦】新加的点也默认解耦
        }
        self.anchors.insert(idx, anchor)
        
        # 仅针对插入的新点计算手柄，绝不覆盖其他点，彻底解决“往下拽”的怪异感
        if 0 < idx < len(self.anchors) - 1:
            p_prev = self.anchors[idx - 1]["pos"]
            p_next = self.anchors[idx + 1]["pos"]
            v = p_next - p_prev
            self.anchors[idx]["handle_in"] = self._clamp_point(p - 0.2 * v)
            self.anchors[idx]["handle_out"] = self._clamp_point(p + 0.2 * v)
        elif idx == 0 and len(self.anchors) > 1:
            v = self.anchors[1]["pos"] - p
            self.anchors[0]["handle_out"] = self._clamp_point(p + 0.25 * v)
        elif idx == len(self.anchors) - 1 and len(self.anchors) > 1:
            v = self.anchors[idx - 1]["pos"] - p
            self.anchors[idx]["handle_in"] = self._clamp_point(p + 0.25 * v)

        self._update_plot()

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            scene_pos = self._map_mouse_scene(event)
            view_pos = self.plotItem.vb.mapSceneToView(scene_pos)
            self._insert_anchor(view_pos.x(), view_pos.y())
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.RightButton:
            pick = self._pick_nearest(event)
            if pick and pick[0] == "anchor":
                idx = pick[1]
                if self.anchors[idx]["locked"] or self.anchors[idx]["lock_x"] is not None:
                    return
                self.anchors.pop(idx)
                self._auto_handles()
                self._update_plot()
                return
            menu = QtWidgets.QMenu(self)
            menu.addAction("默认视图", self.reset_view)
            menu.exec(event.globalPosition().toPoint())
            return

        if event.button() == QtCore.Qt.LeftButton:
            pick = self._pick_nearest(event)
            if pick is None:
                super().mousePressEvent(event)
                return
            if pick[0] == "handle":
                self.drag_mode = "handle"
                self.drag_idx = pick[1]
                self.drag_handle = pick[2]
                return
            if pick[0] == "anchor":
                self.drag_mode = "anchor"
                self.drag_idx = pick[1]
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_mode is None:
            super().mouseMoveEvent(event)
            return
        scene_pos = self._map_mouse_scene(event)
        view_pos = self.plotItem.vb.mapSceneToView(scene_pos)
        x, y = view_pos.x(), view_pos.y()

        self._auto_expand(x, y)

        if self.lock_min_x_value is not None:
            x = max(x, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            x = min(x, self.lock_max_x_value)
        x = min(max(x, self.x_min), self.x_max)
        if self.lock_min_y_value is not None:
            y = max(y, self.lock_min_y_value)
        y = min(max(y, self.y_min), self.y_max)

        if self.drag_mode == "anchor":
            a = self.anchors[self.drag_idx]
            if a["locked"] and a["lock_x"] is None:
                return
            if a["lock_x"] is not None:
                x = a["lock_x"]

            if self.enforce_monotonic_x:
                left, right = self._neighbor_x_limits(self.drag_idx)
                x = min(max(x, left), right)

            delta = np.array([x, y], dtype=float) - a["pos"]
            a["pos"] = np.array([x, y], dtype=float)
            a["handle_in"] = self._clamp_point(a["handle_in"] + delta)
            a["handle_out"] = self._clamp_point(a["handle_out"] + delta)

        elif self.drag_mode == "handle":
            a = self.anchors[self.drag_idx]
            hp = np.array([x, y], dtype=float)

            if self.enforce_monotonic_x:
                hmin, hmax = self._handle_x_limits(self.drag_idx, self.drag_handle)
                hp[0] = min(max(hp[0], hmin), hmax)

            if self.drag_idx == 0 and self.drag_handle == "handle_out":
                hp[0] = max(hp[0], a["pos"][0])
            if self.drag_idx == len(self.anchors) - 1 and self.drag_handle == "handle_in":
                hp[0] = min(hp[0], a["pos"][0])

            if self.drag_handle == "handle_in":
                a["handle_in"] = hp
                if a["link"]:
                    v = a["pos"] - hp
                    a["handle_out"] = self._clamp_point(a["pos"] + v)
            else:
                a["handle_out"] = hp
                if a["link"]:
                    v = a["pos"] - hp
                    a["handle_in"] = self._clamp_point(a["pos"] + v)

        self._update_plot()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.drag_mode = None
            self.drag_idx = None
            self.drag_handle = None
        super().mouseReleaseEvent(event)


class SpeedCurveEditor(BezierCurveEditor):
    def __init__(self, title, x_label, left_label, right_label, x_range, right_range, parent=None):
        # 随便传一个左轴 range，因为左轴我们不管了（全权交由 traj_plot 联动控制）
        super().__init__(title, x_label, left_label, x_range, (0.0, 100.0), parent=parent,
                         lock_min_x_value=0.0, lock_min_y_value=0.0, enforce_monotonic_x=True, use_folded_axis=True)

        self.setLabel('right', right_label)
        self.showAxis('right')

        self.default_right_range = right_range
        self.right_min, self.right_max = right_range

        self.speed_vb = pg.ViewBox()
        self.plotItem.scene().addItem(self.speed_vb)
        self.plotItem.getAxis('right').linkToView(self.speed_vb)
        self.speed_vb.setXLink(self.plotItem.vb)
        self.speed_vb.setRange(xRange=x_range, yRange=right_range, padding=0.05)
        self.speed_vb.setMouseMode(pg.ViewBox.PanMode)
        self.speed_vb.setLimits(xMin=0.0, yMin=0.0)

        self.plotItem.vb.sigResized.connect(self._update_speed_view)
        self._update_speed_view()

        # 【淡绿色参考线】：仅做高度展示，完全不受鼠标干涉，透明度50%
        self.ref_curve = pg.PlotDataItem(pen=pg.mkPen(color=(140, 230, 160, 127), width=3))
        self.ref_curve.setVisible(True)
        self.plotItem.addItem(self.ref_curve)

        self.plotItem.removeItem(self.curve_item)
        self.plotItem.removeItem(self.handle_lines)
        self.plotItem.removeItem(self.anchor_scatter)
        self.plotItem.removeItem(self.handle_scatter)

        self.curve_item = pg.PlotDataItem(pen=pg.mkPen(color=(255, 60, 60), width=2))
        self.handle_lines = pg.PlotDataItem(pen=pg.mkPen(color=(80, 80, 80), width=1))
        self.anchor_scatter = pg.ScatterPlotItem(size=7, brush=pg.mkBrush(255, 80, 80), pen=pg.mkPen(200, 50, 50))
        self.handle_scatter = pg.ScatterPlotItem(size=6, brush=pg.mkBrush(80, 120, 255), pen=pg.mkPen(30, 90, 200))
        # 红色速度曲线及控制点全部放入右侧坐标系 (speed_vb)
        self.speed_vb.addItem(self.curve_item)
        self.speed_vb.addItem(self.handle_lines)
        self.speed_vb.addItem(self.anchor_scatter)
        self.speed_vb.addItem(self.handle_scatter)

        self.legend = pg.LegendItem(offset=(10, 10))
        self.legend.setParentItem(self.plotItem.graphicsItem())
        self.legend.addItem(self.ref_curve, "高度参考(左轴)")
        self.legend.addItem(self.curve_item, "速度曲线(右轴)")

    def _update_speed_view(self):
        self.speed_vb.setGeometry(self.plotItem.vb.sceneBoundingRect())
        self.speed_vb.linkedViewChanged(self.plotItem.vb, self.speed_vb.XAxis)

    # 【核心修复】：重写限幅函数，强行使用 right_min 和 right_max，否则红线永远飞不过左侧的高度轴极值
    def _clamp_point(self, p):
        x = p[0]
        y = p[1]
        if self.lock_min_x_value is not None:
            x = max(x, self.lock_min_x_value)
        if self.lock_max_x_value is not None:
            x = min(x, self.lock_max_x_value)
        x = min(max(x, self.x_min), self.x_max)
        
        y = max(y, 0.0) # 速度下限为 0
        y = min(max(y, self.right_min), self.right_max) # 受控于右纵轴
        return np.array([x, y], dtype=float)

    def update_bounds(self, x_range, right_range, keep_view=True):
        x0, x1 = x_range
        x0 = max(x0, 0.0)
        if self.lock_max_x_value is not None:
            x1 = min(x1, self.lock_max_x_value)
        self.x_min, self.x_max = x0, x1
        self.right_min, self.right_max = max(right_range[0], 0.0), right_range[1]
        self.default_x_range = (self.x_min, self.x_max)

        if not keep_view:
            self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), padding=0.05)
            self.speed_vb.setRange(yRange=(self.right_min, self.right_max), padding=0.05)
            return

        cur_x, _ = self.plotItem.vb.viewRange()
        _, cur_right = self.speed_vb.viewRange()

        new_x0 = max(cur_x[0], self.x_min)
        new_x1 = min(cur_x[1], self.x_max)
        new_r0 = max(cur_right[0], self.right_min)
        new_r1 = min(cur_right[1], self.right_max)

        if new_x0 >= new_x1:
            self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), padding=0.05)
        else:
            self.plotItem.vb.setRange(xRange=(new_x0, new_x1), padding=0.0)

        if new_r0 >= new_r1:
            self.speed_vb.setRange(yRange=(self.right_min, self.right_max), padding=0.05)
        else:
            self.speed_vb.setRange(yRange=(new_r0, new_r1), padding=0.0)

    def set_ranges(self, x_range, right_range):
        x0, x1 = x_range
        x0 = max(x0, 0.0)
        if self.lock_max_x_value is not None:
            x1 = min(x1, self.lock_max_x_value)
        self.x_min, self.x_max = x0, x1
        self.right_min, self.right_max = max(right_range[0], 0.0), right_range[1]
        self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max), padding=0.05)
        self.speed_vb.setRange(yRange=(self.right_min, self.right_max), padding=0.05)
        self._update_speed_view()

    def reset_view(self):
        if not self.anchors:
            return

        xs = [a["pos"][0] for a in self.anchors]
        ys_speed = [a["pos"][1] for a in self.anchors]
        for a in self.anchors:
            xs.extend([a["handle_in"][0], a["handle_out"][0]])
            ys_speed.extend([a["handle_in"][1], a["handle_out"][1]])

        cx, cy = self.curve_item.getData()
        if cx is not None and len(cx) > 0:
            xs.extend(cx)
            ys_speed.extend(cy)

        min_x, max_x = min(xs), max(xs)
        min_s, max_s = min(ys_speed), max(ys_speed)

        span_x = max_x - min_x
        if span_x < 1e-3:
            span_x = max(self.default_x_range[1] - self.default_x_range[0], 1.0)
            center_x = (min_x + max_x) / 2
            min_x = center_x - span_x / 2
            max_x = center_x + span_x / 2

        span_s = max_s - min_s
        if span_s < 1e-3:
            span_s = max(self.default_right_range[1] - self.default_right_range[0], 3000.0)
            center_s = (min_s + max_s) / 2
            min_s = center_s - span_s / 2
            max_s = center_s + span_s / 2

        new_x = (min_x - span_x * 0.05, max_x + span_x * 0.05)
        new_right = (max(0.0, min_s - span_s * 0.05), max_s + span_s * 0.05)

        if self.lock_min_x_value is not None: new_x = (max(self.lock_min_x_value, new_x[0]), new_x[1])
        if self.lock_max_x_value is not None: new_x = (new_x[0], min(self.lock_max_x_value, new_x[1]))

        self.plotItem.vb.setRange(xRange=new_x, padding=0.0)
        self.speed_vb.setRange(yRange=new_right, padding=0.0)
        self.x_min, self.x_max = new_x
        self.right_min, self.right_max = new_right
        self._update_plot()

    def set_reference_curve(self, x, y):
        self.ref_curve.setData(x, y)

    def _auto_expand(self, x, y):
        changed_x = False
        changed_y = False
        span_x = max(self.x_max - self.x_min, 1e-6)
        span_y = max(self.right_max - self.right_min, 1e-6)

        if self.lock_max_x_value is None and x > self.x_max:
            self.x_max = x + span_x * 0.1
            changed_x = True
        if y > self.right_max:
            self.right_max = y + span_y * 0.1
            changed_y = True

        self.x_min = max(self.x_min, 0.0)
        self.right_min = max(self.right_min, 0.0)

        if changed_x:
            self.plotItem.vb.setRange(xRange=(self.x_min, self.x_max))
        if changed_y:
            self.speed_vb.setRange(yRange=(self.right_min, self.right_max))

    def _map_mouse_scene(self, event):
        pos = event.position().toPoint()
        return self.mapToScene(pos)

    def _pick_nearest(self, event):
        scene_pos = self._map_mouse_scene(event)
        best = None
        best_d = None

        for i, a in enumerate(self.anchors):
            p = a["pos"]
            scene_p = self.speed_vb.mapViewToScene(QtCore.QPointF(p[0], p[1]))
            dx = scene_p.x() - scene_pos.x()
            dy = scene_p.y() - scene_pos.y()
            d = dx * dx + dy * dy
            if best is None or d < best_d:
                best = ("anchor", i)
                best_d = d

            for hname in ("handle_in", "handle_out"):
                hp = a[hname]
                if np.allclose(hp, a["pos"]):
                    continue
                scene_h = self.speed_vb.mapViewToScene(QtCore.QPointF(hp[0], hp[1]))
                dx = scene_h.x() - scene_pos.x()
                dy = scene_h.y() - scene_pos.y()
                d = dx * dx + dy * dy
                if best is None or d < best_d:
                    best = ("handle", i, hname)
                    best_d = d

        if best is None or best_d > self.pick_radius_px * self.pick_radius_px:
            return None
        return best

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            scene_pos = self._map_mouse_scene(event)
            view_pos = self.speed_vb.mapSceneToView(scene_pos)
            self._insert_anchor(view_pos.x(), view_pos.y())
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_mode is None:
            super().mouseMoveEvent(event)
            return
        scene_pos = self._map_mouse_scene(event)
        view_pos = self.speed_vb.mapSceneToView(scene_pos)
        x, y = view_pos.x(), view_pos.y()

        self._auto_expand(x, y)

        x = min(max(x, 0.0), self.x_max)
        if self.lock_max_x_value is not None:
            x = min(x, self.lock_max_x_value)
        y = min(max(y, 0.0), self.right_max)

        if self.drag_mode == "anchor":
            a = self.anchors[self.drag_idx]
            if a["lock_x"] is not None:
                x = a["lock_x"]

            left, right = self._neighbor_x_limits(self.drag_idx)
            x = min(max(x, left), right)

            delta = np.array([x, y], dtype=float) - a["pos"]
            a["pos"] = np.array([x, y], dtype=float)
            a["handle_in"] = self._clamp_point(a["handle_in"] + delta)
            a["handle_out"] = self._clamp_point(a["handle_out"] + delta)

        elif self.drag_mode == "handle":
            a = self.anchors[self.drag_idx]
            hp = np.array([x, y], dtype=float)
            hmin, hmax = self._handle_x_limits(self.drag_idx, self.drag_handle)
            hp[0] = min(max(hp[0], hmin), hmax)

            if self.drag_handle == "handle_in":
                a["handle_in"] = hp
                if a["link"]:
                    v = a["pos"] - hp
                    a["handle_out"] = self._clamp_point(a["pos"] + v)
            else:
                a["handle_out"] = hp
                if a["link"]:
                    v = a["pos"] - hp
                    a["handle_in"] = self._clamp_point(a["pos"] + v)

        self._update_plot()
