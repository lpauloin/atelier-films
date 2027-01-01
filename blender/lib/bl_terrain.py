"""bl_terrain.py: what the scenes built on real elevation data share (1 unit = 1 km, y to the north).

    data_root()                            the shared data folder, with its final slash: ATELIER_DATA, or data/ at the root
                                           of the repository
    read_terrain(folder, exaggeration=1)   frame.json and elevation.npy of a terrain folder ->
                                           (frame, h, step, x0, x1, y0, y1): the JSON, the heights in km (rows from north
                                           to south), the distance between two samples and the covered rectangle, in km
    height_at(h, x0, y1, step, x, y)       the height of the terrain at (x, y): bilinear, clamped to the edges
    grid_mesh(scene, name, g, x0, y1, step)    a smooth mesh of quads from a grid of heights, linked to the scene -> object

A terrain folder is made by `atelier elevation`: see docs/data.md. Only grid_mesh needs Blender; the rest is plain
numpy and is tested outside it (tests/test_blender_lib.py).
"""

import json
import os

import numpy as np


def data_root():
    return os.path.join(os.environ.get("ATELIER_DATA") or os.path.dirname(os.path.abspath(__file__)) + "/../../data", "")


def read_terrain(folder, exaggeration=1.0):
    with open(folder + "frame.json") as f:
        C = json.load(f)
    h = np.load(folder + "elevation.npy") / 1000
    if exaggeration != 1.0:
        h = h * exaggeration
    return C, h, C["STEP"] / 1000, C["X0"] / 1000, C["X1"] / 1000, C["Y0"] / 1000, C["Y1"] / 1000


def height_at(h, x0, y1, step, x, y):
    u = min(max((x - x0) / step, 0), h.shape[1] - 1.001)
    v = min(max((y1 - y) / step, 0), h.shape[0] - 1.001)
    i, j = int(v), int(u)
    a, b = v - i, u - j
    return float(h[i, j] * (1 - a) * (1 - b) + h[i + 1, j] * a * (1 - b) + h[i, j + 1] * (1 - a) * b + h[i + 1, j + 1] * a * b)


def grid_mesh(sc, name, g, x0, y1, step):
    import bpy

    H_, W_ = g.shape
    me = bpy.data.meshes.new(name)
    v = np.empty((H_ * W_, 3), np.float32)
    v[:, 0] = np.tile(x0 + np.arange(W_) * step, H_)
    v[:, 1] = np.repeat(y1 - np.arange(H_) * step, W_)
    v[:, 2] = g.ravel()
    i = np.arange(H_ * W_).reshape(H_, W_)
    f = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4).astype(np.int32)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.update()
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    return o
