import os
import datetime

from utils.io import load_trajectory_file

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
