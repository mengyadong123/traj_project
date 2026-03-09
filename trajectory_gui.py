import sys
import math
import os
import datetime
import numpy as np
from PySide6 import QtCore, QtWidgets, QtGui
import pyqtgraph as pg
import pyqtgraph.opengl as gl

# WGS84
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
R_EARTH_AVG_KM = 6371.0


def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + h_m) * cos_lat * math.cos(lon)
    y = (N + h_m) * cos_lat * math.sin(lon)
    z = (N * (1 - WGS84_E2) + h_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def ecef_to_geodetic(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        h = p / math.cos(lat) - N
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * (N / (N + h))))
    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    h = p / math.cos(lat) - N
    return math.degrees(lat), math.degrees(lon), h


def angular_distance(lat1, lon1, lat2, lon2):
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * math.asin(min(1.0, math.sqrt(a)))


def bearing(lat1, lon1, lat2, lon2):
    dlon = lon2 - lon1
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return math.atan2(y, x)


def great_circle_path(lon1, lat1, lon2, lat2, ratios):
    def ll_to_vec(lon, lat):
        lon_r = math.radians(lon)
        lat_r = math.radians(lat)
        return np.array([
            math.cos(lat_r) * math.cos(lon_r),
            math.cos(lat_r) * math.sin(lon_r),
            math.sin(lat_r)
        ], dtype=float)

    v1 = ll_to_vec(lon1, lat1)
    v2 = ll_to_vec(lon2, lat2)
    dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
    sigma = math.acos(dot)

    lons = []
    lats = []
    if sigma < 1e-9:
        lons = [lon1] * len(ratios)
        lats = [lat1] * len(ratios)
        return np.array(lons), np.array(lats)

    sin_sigma = math.sin(sigma)
    for f in ratios:
        if f < -0.5:
            f = -0.5
        if f > 2.0:
            f = 2.0
        A = math.sin((1 - f) * sigma) / sin_sigma
        B = math.sin(f * sigma) / sin_sigma
        v = A * v1 + B * v2
        v = v / np.linalg.norm(v)
        lat = math.degrees(math.asin(v[2]))
        lon = math.degrees(math.atan2(v[1], v[0]))
        lons.append(lon)
        lats.append(lat)
    return np.array(lons), np.array(lats)


def move_latlon(lon, lat, norm_vec, offset_km):
    lat1_rad = math.radians(lat)
    lon1_rad = math.radians(lon)
    bearing_rad = math.atan2(norm_vec[0], norm_vec[1])
    d_rad = offset_km / R_EARTH_AVG_KM
    lat2_rad = math.asin(math.sin(lat1_rad) * math.cos(d_rad) +
                         math.cos(lat1_rad) * math.sin(d_rad) * math.cos(bearing_rad))
    if abs(math.cos(lat1_rad)) < 1e-12 and d_rad != 0:
        lon2_rad = lon1_rad + bearing_rad if lat1_rad > 0 else lon1_rad - bearing_rad
    else:
        lon2_rad = lon1_rad + math.atan2(math.sin(bearing_rad) * math.sin(d_rad) * math.cos(lat1_rad),
                                         math.cos(d_rad) - math.sin(lat1_rad) * math.sin(lat2_rad))
    return math.degrees(lon2_rad), math.degrees(lat2_rad)


def load_texture_from_file(path):
    img = QtGui.QImage(path)
    if img.isNull():
        raise RuntimeError(f"无法读取贴图文件: {path}")
    img = img.convertToFormat(QtGui.QImage.Format_RGBA8888)
    w, h = img.width(), img.height()
    bytes_per_line = img.bytesPerLine()
    size = img.sizeInBytes()
    buf = img.bits()
    arr = np.frombuffer(buf, dtype=np.uint8, count=size)
    arr = arr.reshape((h, bytes_per_line))[:, :w * 4]
    arr = arr.reshape((h, w, 4)).copy()
    return arr


def build_textured_sphere(radius_km, rows=60, cols=120, texture_path="earth.jpg"):
    texture_rgba = load_texture_from_file(texture_path)
    th, tw, _ = texture_rgba.shape

    verts = []
    uvs = []
    for i in range(rows + 1):
        v = i / rows
        lat = (0.5 - v) * math.pi
        for j in range(cols + 1):
            u = j / cols
            lon = u * 2 * math.pi - math.pi
            x = radius_km * math.cos(lat) * math.cos(lon)
            y = radius_km * math.cos(lat) * math.sin(lon)
            z = radius_km * math.sin(lat)
            verts.append([x, y, z])
            uvs.append([u, v])

    verts = np.array(verts, dtype=float)
    uvs = np.array(uvs, dtype=float)

    faces = []
    for i in range(rows):
        for j in range(cols):
            idx = i * (cols + 1) + j
            faces.append([idx, idx + 1, idx + cols + 1])
            faces.append([idx + 1, idx + cols + 2, idx + cols + 1])
    faces = np.array(faces, dtype=int)

    u = uvs[:, 0]
    v = uvs[:, 1]
    x = np.clip((u * (tw - 1)).astype(int), 0, tw - 1)
    y = np.clip((v * (th - 1)).astype(int), 0, th - 1)
    colors = texture_rgba[y, x] / 255.0

    md = gl.MeshData(vertexes=verts, faces=faces)
    md.setVertexColors(colors)
    item = gl.GLMeshItem(meshdata=md, smooth=True, shader='shaded', drawFaces=True, drawEdges=False)
    item.setGLOptions('opaque')
    return item


def load_trajectory_file(path):
    times = []
    xyz = []
    speeds = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line[0].isalpha() or line[0] in "#;":
                continue
            parts = line.split()
            try:
                nums = [float(p) for p in parts]
            except ValueError:
                continue
            if len(nums) < 4:
                continue
            times.append(nums[0])
            xyz.append(nums[1:4])
            if len(nums) >= 7:
                vx, vy, vz = nums[4:7]
                speeds.append(math.sqrt(vx * vx + vy * vy + vz * vz))

    if not xyz:
        raise RuntimeError(f"轨迹文件无有效数据: {path}")

    times = np.array(times, dtype=float)
    xyz = np.array(xyz, dtype=float)
    speeds = np.array(speeds, dtype=float) if speeds else None
    return times, xyz, speeds


def default_output_filename():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"missile_traj_{ts}.txt"


class TrajectoryData:
    def __init__(self, path, color_rgba):
        self.path = path
        self.name = os.path.basename(path)
        self.size = os.path.getsize(path)
        self.mtime = os.path.getmtime(path)
        self.color = color_rgba
        self.times = None
        self.xyz = None
        self.speeds = None
        self.item_earth = None
        self.checkbox = None
        self.edit_btn = None

    def ensure_loaded(self):
        if self.xyz is None:
            self.times, self.xyz, self.speeds = load_trajectory_file(self.path)
        return self.times, self.xyz, self.speeds

    def date_text(self):
        return datetime.datetime.fromtimestamp(self.mtime).strftime("%Y-%m-%d %H:%M:%S")

    def size_text(self):
        if self.size < 1024:
            return f"{self.size} B"
        if self.size < 1024 * 1024:
            return f"{self.size / 1024.0:.1f} KB"
        return f"{self.size / (1024.0 * 1024.0):.2f} MB"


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


class FoldedAxisItem(pg.AxisItem):
    """自定义X坐标轴，处理展开折返时的文本显示。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_ratio = 1.0

    def set_max_ratio(self, r):
        self.max_ratio = r
        self.picture = None
        self.update()

    def tickStrings(self, values, scale, spacing):
        strings = []
        for v in values:
            if self.max_ratio <= 1.0:
                val = v
            else:
                if v <= self.max_ratio:
                    val = v
                else:
                    val = 2.0 * self.max_ratio - v
            strings.append(f"{val:.2f}")
        return strings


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


class TrajectoryApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("轨迹编辑器")
        self.resize(1700, 950)
        self.statusBar().showMessage("就绪")

        self._updating = False
        self._first_bounds_update = True
        self._pending_reset_secondary_views = False
        self._edit_btn_lock = False
        self._last_s_max = None

        self.import_dirs = []
        self.traj_map = {}
        self.active_traj_path = None

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        central_layout = QtWidgets.QVBoxLayout(central)
        central_layout.setContentsMargins(6, 6, 6, 6)

        main_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main_splitter.setHandleWidth(8)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setStyleSheet("QSplitter::handle { background-color: #b0b0b0; }")
        central_layout.addWidget(main_splitter)

        # 左侧面板
        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        left_layout.setSpacing(8)

        param_group = QtWidgets.QGroupBox("参数设置")
        param_layout = QtWidgets.QFormLayout(param_group)

        self.launch_lat = QtWidgets.QLineEdit("40.45")
        self.launch_lon = QtWidgets.QLineEdit("100.15")
        self.launch_h = QtWidgets.QLineEdit("0")
        self.impact_lat = QtWidgets.QLineEdit("36.9")
        self.impact_lon = QtWidgets.QLineEdit("93.85")
        self.impact_h = QtWidgets.QLineEdit("0")
        self.apogee_h = QtWidgets.QLineEdit("100")
        self.output_file = QtWidgets.QLineEdit(default_output_filename())

        param_layout.addRow("发射纬度(度)", self.launch_lat)
        param_layout.addRow("发射经度(度)", self.launch_lon)
        param_layout.addRow("发射高度(km)", self.launch_h)
        param_layout.addRow("落点纬度(度)", self.impact_lat)
        param_layout.addRow("落点经度(度)", self.impact_lon)
        param_layout.addRow("落点高度(km)", self.impact_h)
        param_layout.addRow("最高点高度(km)", self.apogee_h)
        param_layout.addRow("导出文件名", self.output_file)
        left_layout.addWidget(param_group)

        self.btn_reset_traj = QtWidgets.QPushButton("重置轨迹曲线")
        self.btn_reset_speed = QtWidgets.QPushButton("重置速度曲线")
        self.btn_reset_lateral = QtWidgets.QPushButton("重置横向偏移")
        self.btn_export = QtWidgets.QPushButton("导出轨迹数据")
        left_layout.addWidget(self.btn_reset_traj)
        left_layout.addWidget(self.btn_reset_speed)
        left_layout.addWidget(self.btn_reset_lateral)
        left_layout.addWidget(self.btn_export)

        import_group = QtWidgets.QGroupBox("轨迹导入")
        import_layout = QtWidgets.QVBoxLayout(import_group)

        dir_btns = QtWidgets.QHBoxLayout()
        self.btn_add_dir = QtWidgets.QPushButton("添加目录")
        self.btn_clear_dir = QtWidgets.QPushButton("清空目录")
        self.btn_refresh = QtWidgets.QPushButton("刷新列表")
        dir_btns.addWidget(self.btn_add_dir)
        dir_btns.addWidget(self.btn_clear_dir)
        dir_btns.addWidget(self.btn_refresh)
        import_layout.addLayout(dir_btns)

        self.dir_list = QtWidgets.QListWidget()
        self.dir_list.setFixedHeight(70)
        import_layout.addWidget(self.dir_list)

        sort_layout = QtWidgets.QHBoxLayout()
        self.sort_key = QtWidgets.QComboBox()
        self.sort_key.addItems(["名称", "大小", "日期"])
        self.sort_order = QtWidgets.QComboBox()
        self.sort_order.addItems(["降序", "升序"])
        sort_layout.addWidget(QtWidgets.QLabel("排序"))
        sort_layout.addWidget(self.sort_key)
        sort_layout.addWidget(self.sort_order)
        import_layout.addLayout(sort_layout)

        self.btn_clear_active = QtWidgets.QPushButton("清除编辑轨迹")
        import_layout.addWidget(self.btn_clear_active)

        self.traj_list = QtWidgets.QTreeWidget()
        self.traj_list.setColumnCount(6)
        self.traj_list.setHeaderLabels(["显示", "颜色", "名称", "大小", "日期", "编辑"])
        self.traj_list.setRootIsDecorated(False)
        self.traj_list.setAlternatingRowColors(True)
        self.traj_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.traj_list.header().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        import_layout.addWidget(self.traj_list)

        left_layout.addWidget(import_group)
        left_layout.addStretch()

        # 右侧面板
        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_layout.setSpacing(8)

        self.gl_view_earth = GLViewWidgetEx(orbit_scale=0.7, pan_scale=0.002)
        self.gl_view_earth.setBackgroundColor('k')

        earth_container = QtWidgets.QWidget()
        earth_layout = QtWidgets.QVBoxLayout(earth_container)
        earth_layout.setContentsMargins(4, 4, 4, 4)
        earth_header = QtWidgets.QHBoxLayout()
        earth_header.addStretch()
        self.btn_reset_view_earth = QtWidgets.QPushButton("还原地球视角")
        self.btn_reset_view_earth.setFixedHeight(26)
        earth_header.addWidget(self.btn_reset_view_earth)
        earth_layout.addLayout(earth_header)
        earth_layout.addWidget(self.gl_view_earth, 1)

        self.traj_plot = BezierCurveEditor(
            title="轨迹曲线（比例-高度）",
            x_label="轨迹比例",
            y_label="高度(km)",
            x_range=(0.0, 1.2),
            y_range=(0.0, 200.0),
            lock_min_x_value=0.0,
            lock_min_y_value=0.0,
            enforce_monotonic_x=False,
            use_folded_axis=False
        )

        self.lateral_plot = BezierCurveEditor(
            title="横向偏移曲线（展开比例-偏移）",
            x_label="真实飞行比例",
            y_label="偏移(km)",
            x_range=(0.0, 1.0),
            y_range=(-50.0, 50.0),
            lock_min_x_value=0.0,
            enforce_monotonic_x=True,
            use_folded_axis=True
        )

        self.speed_plot = SpeedCurveEditor(
            title="速度曲线（展开比例-速度）",
            x_label="真实飞行比例",
            left_label="高度(km)",
            right_label="速度(m/s)",
            x_range=(0.0, 1.0),
            right_range=(0.0, 3000.0)
        )
        
        # 将速度曲线图的左侧高度坐标轴强制绑定到轨迹图
        self.speed_plot.plotItem.setYLink(self.traj_plot.plotItem)

        plots_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        plots_splitter.setHandleWidth(8)
        plots_splitter.setChildrenCollapsible(False)
        plots_splitter.setStyleSheet("QSplitter::handle { background-color: #b0b0b0; }")
        plots_splitter.addWidget(self.traj_plot)
        plots_splitter.addWidget(self.lateral_plot)
        plots_splitter.addWidget(self.speed_plot)
        plots_splitter.setStretchFactor(0, 1)
        plots_splitter.setStretchFactor(1, 1)
        plots_splitter.setStretchFactor(2, 1)

        self.right_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.right_splitter.setHandleWidth(8)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.setStyleSheet("QSplitter::handle { background-color: #b0b0b0; }")
        self.right_splitter.addWidget(earth_container)
        self.right_splitter.addWidget(plots_splitter)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 1)

        right_layout.addWidget(self.right_splitter)

        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 4)

        self.message_bar = QtWidgets.QLabel("就绪")
        self.message_bar.setFrameShape(QtWidgets.QFrame.Panel)
        self.message_bar.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.message_bar.setStyleSheet("padding: 4px; background: #f5f5f5;")
        self.message_bar.setMinimumHeight(24)
        central_layout.addWidget(self.message_bar)

        self._msg_timer = QtCore.QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(lambda: self.message_bar.setText("就绪"))

        self.N = 400
        self.last_xyz_res = None
        self.last_r0 = None
        self.last_r1 = None
        self.last_R = None
        self.last_center_disp = None
        self.last_xyz_disp = None
        self.last_t_resample = None

        self.earth_item = None
        self.traj_item_earth = None
        self._init_3d()

        self.btn_reset_traj.clicked.connect(self.reset_traj_curve)
        self.btn_reset_speed.clicked.connect(self.reset_speed_curve)
        self.btn_reset_lateral.clicked.connect(self.reset_lateral_curve)
        self.btn_export.clicked.connect(self.export_trajectory)
        self.btn_reset_view_earth.clicked.connect(self.reset_view_earth)

        self.btn_add_dir.clicked.connect(self.add_import_dir)
        self.btn_clear_dir.clicked.connect(self.clear_import_dirs)
        self.btn_refresh.clicked.connect(self.refresh_trajectory_list)
        self.sort_key.currentIndexChanged.connect(self.refresh_trajectory_list)
        self.sort_order.currentIndexChanged.connect(self.refresh_trajectory_list)
        self.btn_clear_active.clicked.connect(self.clear_active_trajectory)

        self.traj_plot.pointsChanged.connect(lambda: self.on_curve_changed("traj"))
        self.lateral_plot.pointsChanged.connect(lambda: self.on_curve_changed("lateral"))
        self.speed_plot.pointsChanged.connect(lambda: self.on_curve_changed("speed"))

        self.reset_speed_curve()
        self.reset_traj_curve()
        self.reset_lateral_curve()
        self.update_trajectory()

        QtCore.QTimer.singleShot(10, self._equalize_views)

    def _equalize_views(self):
        total = self.right_splitter.height()
        half = total // 2
        self.right_splitter.setSizes([half, half])

    def show_message(self, text, timeout_ms=4000):
        self.message_bar.setText(text)
        self.statusBar().showMessage(text, timeout_ms)
        self._msg_timer.stop()
        if timeout_ms > 0:
            self._msg_timer.start(timeout_ms)

    def _init_3d(self):
        self.earth_item = build_textured_sphere(WGS84_A / 1000.0)
        self.gl_view_earth.addItem(self.earth_item)

        self.traj_item_earth = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1, 0.3, 0.3, 1),
                                                 width=2, antialias=True)
        self.gl_view_earth.addItem(self.traj_item_earth)
        self.gl_view_earth.setCameraPosition(distance=WGS84_A / 1000.0 * 2.4, elevation=0, azimuth=90)

    def parse_inputs(self):
        lat0 = float(self.launch_lat.text())
        lon0 = float(self.launch_lon.text())
        h0 = float(self.launch_h.text())
        lat1 = float(self.impact_lat.text())
        lon1 = float(self.impact_lon.text())
        h1 = float(self.impact_h.text())
        h_apex = float(self.apogee_h.text())
        return lat0, lon0, h0, lat1, lon1, h1, h_apex

    def reset_traj_curve(self):
        lat0, lon0, h0, lat1, lon1, h1, h_apex = self.parse_inputs()
        max_h = max(100.0, h_apex * 1.5)
        self.traj_plot.set_ranges((0.0, 1.2), (0.0, max_h))
        points = [(0.0, h0), (0.5, h_apex), (1.0, h1)]
        self.traj_plot.set_curve_from_points(points, lock_ends=True, end_x_fixed=(0.0, 1.0))
        self.update_trajectory()
        self.traj_plot.reset_view()

    def reset_lateral_curve(self):
        self.lateral_plot.set_ranges((0.0, 1.0), (-50.0, 50.0))
        points = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)]
        self.lateral_plot.set_curve_from_points(points, lock_ends=True, end_x_fixed=(0.0, 1.0))
        self.update_trajectory()
        self.lateral_plot.reset_view()

    def reset_speed_curve(self):
        # 按照需求定制默认的抛物线速度曲线
        v0 = 0.0
        v_peak = 2500.0
        v_end = 500.0
        
        # 默认速度视图区间 [0, 3000]
        v_max = 3000.0

        self.speed_plot.set_ranges((0.0, 1.0), (0.0, v_max))
        # 设定首、中、尾三个锚点
        points = [(0.0, v0), (0.5, v_peak), (1.0, v_end)]
        self.speed_plot.set_curve_from_points(points)
        self.speed_plot.enforce_endpoints(0.0, 1.0)
        self.update_trajectory()
        self.speed_plot.reset_view()

    def on_curve_changed(self, source=None):
        if self._updating:
            return
        if source == "traj":
            self._pending_reset_secondary_views = True
        self.update_trajectory()

    def build_rotation_matrix(self, r0, r1, center_km):
        n = np.cross(r0, r1)
        if np.linalg.norm(n) < 1e-6:
            n = np.array([0, 1, 0], dtype=float)
        n = n / np.linalg.norm(n)
        up = center_km / max(np.linalg.norm(center_km), 1e-6)
        x_axis = np.cross(n, up)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1, 0, 0], dtype=float)
        x_axis = x_axis / np.linalg.norm(x_axis)
        z_axis = np.cross(x_axis, n)
        z_axis = z_axis / np.linalg.norm(z_axis)
        return np.vstack([x_axis, n, z_axis])

    def apply_transform(self, R):
        mat = QtGui.QMatrix4x4()
        mat.setRow(0, QtGui.QVector4D(R[0, 0], R[0, 1], R[0, 2], 0))
        mat.setRow(1, QtGui.QVector4D(R[1, 0], R[1, 1], R[1, 2], 0))
        mat.setRow(2, QtGui.QVector4D(R[2, 0], R[2, 1], R[2, 2], 0))
        mat.setRow(3, QtGui.QVector4D(0, 0, 0, 1))
        self.earth_item.setTransform(mat)
        self.traj_item_earth.setTransform(mat)
        for data in self.traj_map.values():
            if data.item_earth is not None:
                data.item_earth.setTransform(mat)

    def reset_view_earth(self):
        self.gl_view_earth.setCameraPosition(distance=WGS84_A / 1000.0 * 2.4, elevation=0, azimuth=90)
        self.update_view_earth(force=True)

    def update_view_earth(self, force=False):
        if self.last_xyz_res is None:
            return
        xyz_km = self.last_xyz_res / 1000.0
        
        # 【防抖和防操作敏感机制】: 旋转中心只和发射点、落点相关，避免拖拽高度/侧移导致中心改变和3D视觉抖动
        r0 = self.last_r0
        r1 = self.last_r1
        center_km = (r0 + r1) / 2.0

        R = self.build_rotation_matrix(r0, r1, center_km)
        self.apply_transform(R)

        xyz_disp = (R @ xyz_km.T).T
        center_disp = (R @ center_km.reshape(3, 1)).reshape(3)

        span = np.ptp(xyz_disp, axis=0)
        max_span = max(span[0], span[1], span[2])
        dist = max(max_span * 2.5, (WGS84_A / 1000.0) * 0.9)

        # 始终同步 Center（恢复 V2 里的平滑手感），但只有 force 时才重置镜头远近
        self.gl_view_earth.opts['center'] = pg.Vector(center_disp[0], center_disp[1], center_disp[2])
        if force:
            self.gl_view_earth.setCameraPosition(distance=dist, elevation=0, azimuth=90)

        self.last_R = R
        self.last_center_disp = center_disp
        self.last_xyz_disp = xyz_disp

    def _compute_expanded_axis(self, ratio_curve):
        max_ratio = float(np.max(ratio_curve))
        if max_ratio <= 1.0 + 1e-6:
            return ratio_curve.copy(), 1.0, None, None, 1.0

        idx_reach = int(np.argmax(ratio_curve >= 1.0 - 1e-6))
        idx_max = int(np.argmax(ratio_curve))

        s = np.zeros_like(ratio_curve)
        for i in range(len(ratio_curve)):
            if i <= idx_reach:
                s[i] = ratio_curve[i]
            elif i <= idx_max:
                s[i] = 1.0 + (ratio_curve[i] - 1.0)
            else:
                s[i] = 1.0 + (max_ratio - 1.0) + (max_ratio - ratio_curve[i])

        s_max = 1.0 + 2.0 * (max_ratio - 1.0)
        red_region = (1.0, 1.0 + (max_ratio - 1.0))
        green_region = (1.0 + (max_ratio - 1.0), s_max)
        return s, s_max, red_region, green_region, max_ratio

    def _sample_points(self, xs, ys, count, x_range):
        if xs.size < 2:
            return []
        x_vals = np.linspace(x_range[0], x_range[1], count)
        y_vals = np.interp(x_vals, xs, ys, left=ys[0], right=ys[-1])
        return list(zip(x_vals, y_vals))

    def _set_curves_from_trajectory(self, times, xyz, speeds):
        lats = []
        lons = []
        hs = []
        for x, y, z in xyz:
            lat, lon, h = ecef_to_geodetic(x, y, z)
            lats.append(lat)
            lons.append(lon)
            hs.append(h)

        lats = np.array(lats, dtype=float)
        lons = np.array(lons, dtype=float)
        hs = np.array(hs, dtype=float)
        heights_km = hs / 1000.0

        lat0, lon0, h0 = lats[0], lons[0], heights_km[0]
        lat1, lon1, h1 = lats[-1], lons[-1], heights_km[-1]

        self.launch_lat.setText(f"{lat0:.6f}")
        self.launch_lon.setText(f"{lon0:.6f}")
        self.launch_h.setText(f"{h0:.3f}")
        self.impact_lat.setText(f"{lat1:.6f}")
        self.impact_lon.setText(f"{lon1:.6f}")
        self.impact_h.setText(f"{h1:.3f}")

        h_apex = float(np.max(heights_km))
        self.apogee_h.setText(f"{h_apex:.3f}")

        lat0_r = math.radians(lat0)
        lon0_r = math.radians(lon0)
        lat1_r = math.radians(lat1)
        lon1_r = math.radians(lon1)

        d12 = angular_distance(lat0_r, lon0_r, lat1_r, lon1_r)
        theta12 = bearing(lat0_r, lon0_r, lat1_r, lon1_r)

        ratio = np.zeros(len(lats), dtype=float)
        lateral = np.zeros(len(lats), dtype=float)
        if d12 < 1e-9:
            ratio = np.linspace(0.0, 1.0, len(lats))
        else:
            for i in range(len(lats)):
                lat_r = math.radians(lats[i])
                lon_r = math.radians(lons[i])
                d13 = angular_distance(lat0_r, lon0_r, lat_r, lon_r)
                theta13 = bearing(lat0_r, lon0_r, lat_r, lon_r)
                xt = math.asin(math.sin(d13) * math.sin(theta13 - theta12))
                at = math.atan2(math.sin(d13) * math.cos(theta13 - theta12), math.cos(d13))
                ratio[i] = at / d12
                lateral[i] = xt * R_EARTH_AVG_KM

        ratio = np.clip(ratio, -0.5, 2.0)
        max_h = max(100.0, h_apex * 1.2)
        sort_idx = np.argsort(ratio)
        traj_points = self._sample_points(
            ratio[sort_idx], heights_km[sort_idx], 5, (0.0, 1.0)
        )

        s_axis, s_max, red_region, green_region, max_ratio = self._compute_expanded_axis(ratio)

        s_sorted_idx = np.argsort(s_axis)
        s_sorted = s_axis[s_sorted_idx]
        lat_sorted = lateral[s_sorted_idx]

        if speeds is not None and len(speeds) == len(s_axis):
            spd_sorted = speeds[s_sorted_idx]
        else:
            if times is None or len(times) != len(s_axis):
                seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / 0.1
            else:
                dt = np.diff(times)
                dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 0.1
                seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
            spd = np.concatenate([seg[:1], seg])
            spd_sorted = spd[s_sorted_idx]

        lat_min = float(np.min(lat_sorted)) if lat_sorted.size else -50.0
        lat_max = float(np.max(lat_sorted)) if lat_sorted.size else 50.0
        lat_span = max(lat_max - lat_min, 1.0)
        lat_range = (lat_min - lat_span * 0.1, lat_max + lat_span * 0.1)

        spd_min = float(np.min(spd_sorted)) if spd_sorted.size else 0.0
        spd_max = float(np.max(spd_sorted)) if spd_sorted.size else self.default_tail_speed
        spd_span = max(spd_max - spd_min, 10.0)
        spd_range = (max(0.0, spd_min - spd_span * 0.1), max(spd_max + spd_span * 0.15, 3000.0))

        self._updating = True
        try:
            self.traj_plot.set_ranges((0.0, 1.2), (0.0, max_h))
            if traj_points:
                self.traj_plot.set_curve_from_points(traj_points, lock_ends=True, end_x_fixed=(0.0, 1.0))

            self.lateral_plot.lock_max_x_value = s_max
            self.lateral_plot.set_ranges((0.0, s_max), lat_range)
            lat_points = self._sample_points(s_sorted, lat_sorted, 5, (0.0, s_max))
            if lat_points:
                self.lateral_plot.set_curve_from_points(lat_points, lock_ends=True, end_x_fixed=(0.0, s_max))

            self.speed_plot.lock_max_x_value = s_max
            spd_points = self._sample_points(s_sorted, spd_sorted, 4, (0.0, s_max))
            self.speed_plot.set_ranges((0.0, s_max), spd_range)
            if spd_points:
                self.speed_plot.set_curve_from_points(spd_points)
                
            self.lateral_plot.enforce_endpoints(0.0, s_max)
            self.speed_plot.enforce_endpoints(0.0, s_max)

            if getattr(self.lateral_plot, 'folded_axis', None):
                self.lateral_plot.folded_axis.set_max_ratio(max_ratio)
            if getattr(self.speed_plot, 'folded_axis', None):
                self.speed_plot.folded_axis.set_max_ratio(max_ratio)

            self.lateral_plot.set_background_regions(red_region, green_region)
            self.speed_plot.set_background_regions(red_region, green_region)
            self.lateral_plot.update_boundary_labels(red_region, green_region, max_ratio)
            self.speed_plot.update_boundary_labels(red_region, green_region, max_ratio)

            self.speed_plot.set_reference_curve(s_axis, heights_km)
            self.lateral_plot.reset_view()
            self.speed_plot.reset_view()
            self.traj_plot.reset_view()
        finally:
            self._updating = False

        self._first_bounds_update = True
        self._pending_reset_secondary_views = True
        self._last_s_max = s_max
        self.update_trajectory()

    def update_trajectory(self):
        if self._updating:
            return
        self._updating = True
        try:
            lat0, lon0, h0, lat1, lon1, h1, h_apex = self.parse_inputs()

            curve_x, curve_y = self.traj_plot.sample_curve(max(self.N, 300))
            if curve_x.size < 2:
                return

            t_src = np.linspace(0.0, 1.0, curve_x.size)
            t_dst = np.linspace(0.0, 1.0, self.N)
            ratio_curve = np.interp(t_dst, t_src, curve_x)
            height_curve = np.interp(t_dst, t_src, curve_y)

            idx0 = np.argmin(np.abs(ratio_curve - 0.0))
            idx1 = np.argmin(np.abs(ratio_curve - 1.0))
            y0 = height_curve[idx0]
            y1 = height_curve[idx1]
            self.launch_h.setText(f"{y0:.3f}")
            self.impact_h.setText(f"{y1:.3f}")
            
            # 【同步更新最高点高度参数】
            h_apex_current = float(np.max(height_curve))
            self.apogee_h.setText(f"{h_apex_current:.3f}")

            height_curve = np.maximum(0.0, height_curve)
            ratio_for_path = np.clip(ratio_curve, -0.5, 2.0)

            s_axis, s_max, red_region, green_region, max_ratio = self._compute_expanded_axis(ratio_curve)
            s_changed = (self._last_s_max is None) or (abs(s_max - self._last_s_max) > 1e-6)

            if s_changed:
                self.lateral_plot.lock_max_x_value = s_max
                self.speed_plot.lock_max_x_value = s_max
                if getattr(self.lateral_plot, 'folded_axis', None):
                    self.lateral_plot.folded_axis.set_max_ratio(max_ratio)
                if getattr(self.speed_plot, 'folded_axis', None):
                    self.speed_plot.folded_axis.set_max_ratio(max_ratio)

            keep_view = not self._first_bounds_update
            if s_changed:
                self.lateral_plot.update_bounds((0.0, s_max), (self.lateral_plot.y_min, self.lateral_plot.y_max), keep_view=keep_view)
                self.speed_plot.update_bounds((0.0, s_max), (self.speed_plot.right_min, self.speed_plot.right_max), keep_view=keep_view)

            if self._pending_reset_secondary_views:
                self.lateral_plot.reset_view()
                self.speed_plot.reset_view()
                self._pending_reset_secondary_views = False

            if self._first_bounds_update:
                self.lateral_plot.reset_view()
                self.speed_plot.reset_view()
                self._first_bounds_update = False

            self.lateral_plot.set_background_regions(red_region, green_region)
            self.speed_plot.set_background_regions(red_region, green_region)
            self.lateral_plot.update_boundary_labels(red_region, green_region, max_ratio)
            self.speed_plot.update_boundary_labels(red_region, green_region, max_ratio)

            self.lateral_plot.trim_anchors_x(s_max)
            self.speed_plot.trim_anchors_x(s_max)
            self.lateral_plot.enforce_endpoints(0.0, s_max)
            self.speed_plot.enforce_endpoints(0.0, s_max)

            lat_x, lat_y = self.lateral_plot.sample_curve(self.N)
            if lat_x.size < 2 or lat_y.size < 2:
                lateral = np.zeros_like(ratio_curve)
            else:
                sort_idx = np.argsort(lat_x)
                lateral = np.interp(s_axis, lat_x[sort_idx], lat_y[sort_idx],
                                    left=lat_y[sort_idx][0], right=lat_y[sort_idx][-1])

            self.speed_plot.set_reference_curve(s_axis, height_curve)

            lons, lats = great_circle_path(lon0, lat0, lon1, lat1, ratio_for_path)

            lon1_r = math.radians(lon0)
            lat1_r = math.radians(lat0)
            lon2_r = math.radians(lon1)
            lat2_r = math.radians(lat1)
            dlon = lon2_r - lon1_r
            X_b = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
            Y_b = math.sin(dlon) * math.cos(lat2_r)
            initial_bearing = math.atan2(Y_b, X_b)
            right_bearing = initial_bearing + math.pi / 2.0
            unit_vec_right = np.array([math.sin(right_bearing), math.cos(right_bearing)], dtype=float)

            xyz = np.zeros((self.N, 3))
            for i in range(self.N):
                offset_km = lateral[i]
                dir_vec = unit_vec_right if offset_km >= 0 else -unit_vec_right
                mag = abs(offset_km)
                lon_off, lat_off = move_latlon(lons[i], lats[i], dir_vec, mag)
                xyz[i, :] = geodetic_to_ecef(lat_off, lon_off, height_curve[i] * 1000.0)

            spd_x, spd_y = self.speed_plot.sample_curve(200)
            if spd_x.size < 2:
                return
            sort_idx = np.argsort(spd_x)
            spd_x = spd_x[sort_idx]
            spd_y = spd_y[sort_idx]
            speeds_val = np.interp(s_axis, spd_x, spd_y, left=spd_y[0], right=spd_y[-1])
            speeds_val = np.maximum(1.0, speeds_val)

            dists = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            avg_v = 0.5 * (speeds_val[1:] + speeds_val[:-1])
            dt = dists / np.maximum(avg_v, 1.0)
            t_path = np.concatenate([[0.0], np.cumsum(dt)])

            if t_path[-1] <= 0:
                return

            t_resample = np.arange(0.0, t_path[-1], 0.1)
            if t_resample.size < 2:
                t_resample = t_path

            x_r = np.interp(t_resample, t_path, xyz[:, 0])
            y_r = np.interp(t_resample, t_path, xyz[:, 1])
            z_r = np.interp(t_resample, t_path, xyz[:, 2])
            xyz_res = np.vstack([x_r, y_r, z_r]).T

            xyz_km = xyz_res / 1000.0
            
            # 【修复视角的关键】：仅从起落点计算视角旋转轴心，避免因为拖拽而乱跳
            r0 = geodetic_to_ecef(lat0, lon0, 0.0) / 1000.0
            r1 = geodetic_to_ecef(lat1, lon1, 0.0) / 1000.0
            center_km = (r0 + r1) / 2.0
            R = self.build_rotation_matrix(r0, r1, center_km)

            xyz_disp = (R @ xyz_km.T).T
            center_disp = (R @ center_km.reshape(3, 1)).reshape(3)

            self.traj_item_earth.setData(pos=xyz_res / 1000.0)

            self.last_xyz_res = xyz_res
            self.last_r0 = r0
            self.last_r1 = r1
            self.last_R = R
            self.last_center_disp = center_disp
            self.last_xyz_disp = xyz_disp
            self.last_t_resample = t_resample
            self._last_s_max = s_max

            self.update_view_earth()
        finally:
            self._updating = False

    def export_trajectory(self):
        try:
            if self.last_xyz_res is None:
                self.show_message("导出失败：当前无轨迹", 4000)
                return

            default_path = self.output_file.text().strip()
            if not default_path:
                default_path = default_output_filename()

            out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "导出轨迹文件", default_path, "Text Files (*.txt);;All Files (*)"
            )
            if not out_path:
                return

            self.output_file.setText(out_path)

            xyz_res = self.last_xyz_res
            t_resample = self.last_t_resample
            if t_resample is None:
                t_resample = np.arange(0.0, len(xyz_res) * 0.1, 0.1)

            v = np.zeros_like(xyz_res)
            for i in range(1, len(t_resample)):
                dtv = t_resample[i] - t_resample[i - 1]
                if dtv <= 0:
                    dtv = 0.1
                v[i, :] = (xyz_res[i, :] - xyz_res[i - 1, :]) / dtv
            if len(t_resample) > 1:
                v[0, :] = v[1, :]

            with open(out_path, "w", encoding="utf-8") as f:
                f.write("Time X Y Z Vx Vy Vz\n")
                for ti, (xi, yi, zi), (vxi, vyi, vzi) in zip(t_resample, xyz_res, v):
                    f.write(
                        f"{ti:.2f} {xi:.6f} {yi:.6f} {zi:.6f} "
                        f"{vxi:.6f} {vyi:.6f} {vzi:.6f} "
                        f"0 0 0 0 0 0 0 0 0 0\n"
                    )

            self.show_message(f"导出成功：{out_path}", 5000)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "导出失败", str(e))
            self.show_message("导出失败", 4000)

    def add_import_dir(self):
        dir_path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择轨迹目录")
        if not dir_path:
            return
        if dir_path not in self.import_dirs:
            self.import_dirs.append(dir_path)
            self.dir_list.addItem(dir_path)
            self.refresh_trajectory_list()
            self.show_message(f"已添加目录：{dir_path}", 3000)

    def clear_import_dirs(self):
        self.import_dirs = []
        self.dir_list.clear()
        for data in self.traj_map.values():
            if data.item_earth is not None:
                self.gl_view_earth.removeItem(data.item_earth)
        self.traj_map = {}
        self.traj_list.clear()
        self.show_message("目录已清空", 3000)

    def refresh_trajectory_list(self):
        if not self.import_dirs:
            self.traj_list.clear()
            self.traj_map = {}
            return

        files = []
        for d in self.import_dirs:
            if not os.path.isdir(d):
                self.show_message(f"目录不存在：{d}", 4000)
                continue
            try:
                for entry in os.scandir(d):
                    if entry.is_file(follow_symlinks=False):
                        files.append(entry.path)
            except PermissionError as e:
                self.show_message(f"无法访问目录：{e}", 4000)
                continue

        if not files:
            self.show_message("所选目录中未找到文件", 4000)

        existing_set = set(files)
        for path in list(self.traj_map.keys()):
            if path not in existing_set:
                data = self.traj_map.pop(path)
                if data.item_earth is not None:
                    self.gl_view_earth.removeItem(data.item_earth)

        def sort_key_fn(p):
            data = self.traj_map.get(p)
            if data is not None:
                size, mtime, name = data.size, data.mtime, data.name
            else:
                try:
                    st = os.stat(p)
                    size, mtime = st.st_size, st.st_mtime
                except OSError:
                    size, mtime = 0, 0
                name = os.path.basename(p)
            key = self.sort_key.currentText()
            if key == "大小":
                return size
            if key == "日期":
                return mtime
            return name.lower()

        reverse = self.sort_order.currentText() == "降序"
        files_sorted = sorted(files, key=sort_key_fn, reverse=reverse)

        self.traj_list.clear()
        color_palette = [
            (1.0, 0.3, 0.3, 1.0), (0.3, 1.0, 0.3, 1.0),
            (0.3, 0.6, 1.0, 1.0), (1.0, 0.8, 0.3, 1.0),
            (0.8, 0.3, 1.0, 1.0), (0.3, 1.0, 1.0, 1.0),
            (1.0, 0.5, 0.1, 1.0), (0.7, 0.7, 0.7, 1.0)
        ]
        color_idx = 0

        for path in files_sorted:
            if path in self.traj_map:
                data = self.traj_map[path]
            else:
                color = color_palette[color_idx % len(color_palette)]
                color_idx += 1
                data = TrajectoryData(path, color)
                self.traj_map[path] = data

            item = QtWidgets.QTreeWidgetItem(self.traj_list)
            item.setText(2, data.name)
            item.setText(3, data.size_text())
            item.setText(4, data.date_text())

            chk = QtWidgets.QCheckBox()
            chk.setChecked(data.item_earth is not None and data.item_earth.isVisible())
            chk.toggled.connect(lambda v, p=path: self.toggle_traj_visible(p, v))
            self.traj_list.setItemWidget(item, 0, chk)
            data.checkbox = chk

            color_label = QtWidgets.QLabel()
            color_label.setFixedSize(16, 16)
            rgb = tuple(int(c * 255) for c in data.color[:3])
            color_label.setStyleSheet(
                f"background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]}); border: 1px solid #555;")
            self.traj_list.setItemWidget(item, 1, color_label)

            btn = QtWidgets.QPushButton("编辑")
            btn.setCheckable(True)
            btn.setChecked(self.active_traj_path == path)
            btn.clicked.connect(lambda checked, p=path: self.set_active_trajectory(p if checked else None))
            self.traj_list.setItemWidget(item, 5, btn)
            data.edit_btn = btn

        if self.active_traj_path and self.active_traj_path not in self.traj_map:
            self.clear_active_trajectory()

        count = len(files_sorted)
        self.show_message(f"共找到 {count} 个文件", 3000)

    def _set_traj_checkbox(self, path, state):
        data = self.traj_map.get(path)
        if data and data.checkbox:
            data.checkbox.blockSignals(True)
            data.checkbox.setChecked(state)
            data.checkbox.blockSignals(False)

    def toggle_traj_visible(self, path, visible):
        data = self.traj_map.get(path)
        if data is None:
            return
        if visible:
            try:
                times, xyz, speeds = data.ensure_loaded()
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "导入失败",
                                               f"无法解析轨迹文件：\n{data.name}\n\n错误：{e}")
                self.show_message(f"轨迹解析失败：{data.name}", 5000)
                self._set_traj_checkbox(path, False)
                return
            if data.item_earth is None:
                item = gl.GLLinePlotItem(pos=xyz / 1000.0, color=data.color, width=2, antialias=True)
                data.item_earth = item
                self.gl_view_earth.addItem(item)
                if self.last_R is not None:
                    self.apply_transform(self.last_R)
            data.item_earth.setVisible(True)
        else:
            if data.item_earth is not None:
                data.item_earth.setVisible(False)

    def set_active_trajectory(self, path):
        if self._edit_btn_lock:
            return
        self._edit_btn_lock = True
        try:
            if path is None:
                self.clear_active_trajectory()
                return

            if self.active_traj_path and self.active_traj_path != path:
                self._set_edit_button_state(self.active_traj_path, False)

            self.active_traj_path = path
            data = self.traj_map.get(path)
            if data is None:
                return

            try:
                times, xyz, speeds = data.ensure_loaded()
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "导入失败",
                                               f"无法解析轨迹文件：\n{data.name}\n\n错误：{e}")
                self.show_message(f"轨迹解析失败：{data.name}", 5000)
                self._set_edit_button_state(path, False)
                self.active_traj_path = None
                return

            self._set_curves_from_trajectory(times, xyz, speeds)
            self.show_message(f"已加载轨迹：{data.name}", 3000)
        finally:
            self._edit_btn_lock = False

    def _set_edit_button_state(self, path, state):
        data = self.traj_map.get(path)
        if data and data.edit_btn:
            data.edit_btn.blockSignals(True)
            data.edit_btn.setChecked(state)
            data.edit_btn.blockSignals(False)

    def clear_active_trajectory(self):
        if self.active_traj_path:
            self._set_edit_button_state(self.active_traj_path, False)
        self.active_traj_path = None
        self.reset_traj_curve()
        self.reset_lateral_curve()
        self.reset_speed_curve()
        self.show_message("已清除编辑轨迹，恢复默认曲线", 3000)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = TrajectoryApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
