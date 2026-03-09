import os
import math
import numpy as np
from PySide6 import QtCore, QtWidgets, QtGui
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from utils.geo import *
from utils.io import *
from utils.graphics import *
from app.gl_view import GLViewWidgetEx
from app.widgets.bezier_editor import BezierCurveEditor, SpeedCurveEditor
from app.models.trajectory import TrajectoryData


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
            print("扫描目录:", d)
            print("扫描到文件:", files)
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
