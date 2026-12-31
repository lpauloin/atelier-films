"""A relief map computed in Blender, replayed with a crisp layer of place names laid over it.

    ReliefMap(folder, i0, i1, names, size)    frames i0..i1 of blender/<folder>, and the pins of `names`

The frames (blender/<folder>/0001.jpg...) and the position on screen of each place on each frame (stages.json, key
"screen") are written by the Blender scene; the names are drawn here, at the size of the film, so that they stay
sharp in 4K.
"""

import functools

import cv2

from atelier.core import settings
from atelier.core.typeset import pin


@functools.lru_cache(6)
def _map_frame(folder, i):
    return cv2.imread(f"{settings.D}/blender/{folder}/{i:04d}.jpg")


@functools.lru_cache(4)
def _map_meta(folder):
    import json

    return json.load(open(f"{settings.D}/blender/{folder}/{'screen' if folder == 'europe' else 'stages'}.json"))


class ReliefMap:
    """Relief map (Blender frames i0..i1 of blender/<folder>) + a sharp layer of names.

    names = [(key, text, start, end, subtitle)], start and end as fractions of the shot; size: size of the names.
    """

    def __init__(s, folder, i0, i1, names=(), size=0.064):
        s.folder, s.i0, s.i1, s.names, s.size = folder, i0, i1, names, size

    def image(s, t, d, W, H, under=None):
        u = min(1.0, max(0.0, (t - 0.25) / max(0.1, d - 0.5)))
        i = int(round(s.i0 + u * (s.i1 - s.i0)))
        a = _map_frame(s.folder, i)
        o = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC) if a.shape[1] != W else a.copy()
        if under:
            o = under(o, None)
        E = _map_meta(s.folder)["screen"]
        for key, txt, a0, a1, subtitle in s.names:
            e = min((u - a0) / 0.10, (a1 - u) / 0.06) if a1 < 1 else (u - a0) / 0.10
            if e > 0:
                x, y = E[key][i - 1]
                o = pin(o, txt, x, y, min(1.0, e), s.size, subtitle)
        return o
