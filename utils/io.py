import os
import datetime
import numpy as np
import math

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

