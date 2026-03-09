import os
import numpy as np
from PySide6 import QtGui
import pyqtgraph.opengl as gl
import math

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


def build_textured_sphere(radius_km, rows=60, cols=120, texture_path=None):
    if texture_path is None:
        # 当前文件所在目录
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 上一级目录就是项目根目录，再进入 assets
        texture_path = os.path.join(base_dir, "..", "assets", "earth.jpg")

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
