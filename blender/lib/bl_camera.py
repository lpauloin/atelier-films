"""bl_camera.py: what the terrain, temple and bridge scenes share about the camera.

    new_camera(scene, name)        create the camera, link it, make it the camera of the scene -> (camera data, object)
    hermite_curve(K, t, tangents="mean", momentum=False)
                                   the value at t of the smooth curve through the keys K = [[t, values…], …]
    motion_blur(scene, camera object, camera data, pose, n, shutter)
                                   real camera motion blur: pose(f) places the camera at frame f; three keys are set
                                   (n-1, n, n+1) and the scene is put on frame n

No depth of field at this scale: a blurred background would look like a scale model, and the mountain must look gigantic.

hermite_curve is a cubic Hermite curve whose speed at each key is chosen by `tangents`:
    "mean"      the mean of the slopes before and after the key: the plain rule (temples, and the terrain scenes by default)
    "harmonic"  their harmonic mean, and zero where the slope changes sign: never overshoots a key (the "monotone" of
                real_terrain.py and standing_title.py, and the only rule of landscape.py)
    "flat"      the mean, and zero where the slope changes sign (the "monotone" of scale_model.py)
    "weighted"  the mean weighted by the length of the other span: even speed through keys unevenly spaced (lava_pit.py)
The curve is flat at both ends unless `momentum` keeps there the slope of the first and of the last span (True), or of
the last span only ("end": a move that starts from rest and does not slow down before its last frame).
The module is imported outside Blender by the tests: bpy is only imported where it is needed.
"""

import numpy as np


def new_camera(sc, name):
    import bpy

    cam = bpy.data.cameras.new(name)
    co = bpy.data.objects.new(name, cam)
    sc.collection.objects.link(co)
    sc.camera = co
    return cam, co


def hermite_curve(K, t, tangents="mean", momentum=False):
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if len(x) == 1 or t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    if tangents == "harmonic":
        m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0)
    elif tangents == "weighted":
        w = np.diff(x)[:, None]
        m[1:-1] = (d[:-1] * w[1:] + d[1:] * w[:-1]) / (w[:-1] + w[1:])
    else:
        m[1:-1] = (d[:-1] + d[1:]) / 2
        if tangents == "flat":
            m[1:-1] = np.where(d[:-1] * d[1:] <= 0, 0, m[1:-1])
        elif tangents != "mean":
            raise ValueError(f'tangents: "mean", "harmonic", "flat" or "weighted", not {tangents!r}')
    if momentum:
        if momentum != "end":
            m[0] = d[0]
        m[-1] = d[-1]
    i = int(np.searchsorted(x, t)) - 1
    h = x[i + 1] - x[i]
    u = (t - x[i]) / h
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * h * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * h * m[i + 1]


def motion_blur(sc, co, cam, pose, n, shutter=0.4):
    co.animation_data_clear()
    cam.animation_data_clear()
    n = int(n)
    for f in (n - 1, n, n + 1):
        pose(max(f, 0))
        co.keyframe_insert("location", frame=f + 1)
        co.keyframe_insert("rotation_euler", frame=f + 1)
    pose(n)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = shutter
    sc.frame_set(n + 1)
