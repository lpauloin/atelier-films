"""A dark photo discovered by lamplight: a circle of warm light follows a path, then the whole photo lights up a little."""

import math

import numpy as np

from atelier.core.engine import smooth
from atelier.framing import window


class LampLight:
    """Dark photo discovered by lamplight: the rest is in the dark, the circle of warm light follows a path and ends up lighting everything a little.

    chemin = [(x, y)…] the path of the lamp (fractions of the frame); r = radius of the light (fraction of the height);
    z = (start, end) zoom; fin = how much the whole photo is lit at the end. A look gives `label(o, t, re)`.
    """

    warmth = (0.90, 0.98, 1.06)  # BGR gains of the light

    def __init__(s, n, chemin=((0.3, 0.5), (0.7, 0.5)), r=0.36, tr=None, fr=None, z=(1.0, 1.06), ancre=None, fin=0.70):
        s.n, s.chemin, s.r, s.tr, s.fr, s.z, s.ancre, s.fin = n, chemin, r, tr, fr, z, ancre, fin

    def fit(s, n, W, H, z=1.0, ancre=None):
        return window.fitted(n, W, H, z, ancre)

    def label(s, o, t, re):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a = s.fit(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * u, s.ancre).astype(np.float32)
        k = smooth(u / 0.85) * (len(s.chemin) - 1)
        i = min(len(s.chemin) - 2, int(k))
        f = smooth(k - i)
        px = (s.chemin[i][0] * (1 - f) + s.chemin[i + 1][0] * f + 0.006 * math.sin(t * 7.0)) * W
        py = (s.chemin[i][1] * (1 - f) + s.chemin[i + 1][1] * f + 0.008 * math.sin(t * 5.3 + 1)) * H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = s.r * H * (1 + 0.03 * math.sin(t * 11.0))
        L = np.exp(-((x - px) ** 2 + (y - py) ** 2) / (r * r))
        amb = 0.10 + s.fin * smooth((u - 0.55) / 0.40)
        L = np.clip(amb + (1.25 - amb) * L * smooth(t / 0.5), 0, 1.25)[..., None]
        o = a * L * np.array(s.warmth, np.float32)
        return s.label(np.clip(o, 0, 255).astype(np.uint8), t, d - t)
