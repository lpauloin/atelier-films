"""A photo that is first its own reflection in rippling water: the camera rises past the waterline and the reflection becomes the photo."""

import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import engine
from atelier.core.engine import smooth
from atelier.core.photos import framing, view
from atelier.views import staging


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


class RisingReflection(staging.Staging):
    """the waterline is in the image from the start: above it the bottom of the real photo, below it its rippling reflection; the camera rises quickly and the photo fills the screen. depart = height of the waterline at the start, eau = fraction of the shot before rising"""

    def __init__(s, n, ancre=None, eau=0.06, monte=0.36, depart=0.74):
        s.n, s.ancre, s.eau, s.monte, s.dep = n, ancre, eau, monte, depart

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a = s.read(s.n, int(W * 1.4))
        cx, cy, zm = framing(s.n, a.shape[1] / a.shape[0])
        cx, cy = s.ancre or (cx, cy)
        im = view(a, W, H, cx, cy, 1.0 + 0.03 * u)
        s.check(s.n, cx, cy, 1.03, W, H)
        e = engine._va((u - s.eau) / s.monte) if hasattr(engine, "_va") else smooth((u - s.eau) / s.monte)
        e = min(1.0, max(0.0, e if 0 <= (u - s.eau) / s.monte <= 1 else float(u > s.eau)))
        o = np.empty_like(im)
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        base = H * (1 - (1 - e) * (1 - s.dep))  # the photo occupies [base - H, base], the reflection below
        if base > 0:
            k = int(math.ceil(base))
            ys = np.arange(min(H, k)) - (base - H)
            o[: min(H, k)] = cv2.remap(im, X[: min(H, k)], np.broadcast_to(ys[:, None].astype(np.float32), (min(H, k), W)).copy(), cv2.INTER_LINEAR)
        if base < H:
            k = max(0, int(math.floor(base)))
            yy = Y[k:] - base
            p = np.clip(yy / H, 0, 1)
            am = H * (0.004 + 0.017 * p) * np.clip(yy / (0.05 * H), 0, 1)
            f = 720 / H
            te = easing.smoothstep_array(yy / (0.30 * H))
            dx = am * (
                np.sin(yy * f * 0.115 / (0.35 + p) - t * 3.6 + 1.4 * np.sin(X[k:] * f * 0.006 + t * 0.7))
                + 0.5 * np.sin(yy * f * 0.26 / (0.4 + p) - t * 5.1 + X[k:] * f * 0.013)
            )
            dy = am * 1.5 * np.sin(yy * f * 0.085 / (0.35 + p) - t * 2.9 + X[k:] * f * 0.009)
            sy = np.clip(H - 1 - yy * 0.93 + dy, 0, H - 1)
            r = cv2.remap(im, np.clip(X[k:] + dx, 0, W - 1).astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
            pe = np.clip(np.sin(yy * f * 0.115 / (0.35 + p) - t * 3.6 + 1.4 * np.sin(X[k:] * f * 0.006 + t * 0.7)), 0, 1) ** 9 * (0.4 + 0.6 * p)
            r = r * (1 - (1 - np.array((0.90, 0.84, 0.74), np.float32) * (0.96 - 0.22 * p)[..., None]) * te[..., None]) + (pe * te * 34)[..., None] * np.array(
                (1.05, 1.0, 0.9)
            )
            o[k:] = _u8(r)
        return o
