"""bl_camera.py: what the terrain, temple and bridge scenes share about the camera.

    new_camera(scene, name)        create the camera, link it, make it the camera of the scene -> (camera data, object)
    hermite_curve(K, t)            the value at t of the smooth curve through the keys K = [[t, values…], …]
    motion_blur(scene, camera object, camera data, pose, n, shutter)
                                   real camera motion blur: pose(f) places the camera at frame f; three keys are set
                                   (n-1, n, n+1) and the scene is put on frame n

No depth of field at this scale: a blurred background would look like a scale model, and the mountain must look gigantic.

hermite_curve is the plain rule (tangent = mean of the two slopes, flat ends) of the two temple scenes. The terrain
scenes keep their own curves: their tangent rules differ ("monotone", "elan"), and merging them would change the flights.
"""

import bpy
import numpy as np


def new_camera(sc, name):
    cam = bpy.data.cameras.new(name)
    co = bpy.data.objects.new(name, cam)
    sc.collection.objects.link(co)
    sc.camera = co
    return cam, co


def hermite_curve(K, t):
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if len(x) == 1 or t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = (d[:-1] + d[1:]) / 2
    i = int(np.searchsorted(x, t)) - 1
    h = x[i + 1] - x[i]
    u = (t - x[i]) / h
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * h * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * h * m[i + 1]


def motion_blur(sc, co, cam, pose, n, obturateur=0.4):
    co.animation_data_clear()
    cam.animation_data_clear()
    n = int(n)
    for f in (n - 1, n, n + 1):
        pose(max(f, 0))
        co.keyframe_insert("location", frame=f + 1)
        co.keyframe_insert("rotation_euler", frame=f + 1)
    pose(n)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = obturateur
    sc.frame_set(n + 1)
