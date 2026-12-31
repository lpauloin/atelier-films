"""A six-sided prism that turns in front of the camera, one photo per side: a sixth of a turn every few beats (a revolving lantern, a display column)."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.core.photos import framing, paste, view
from atelier.views import staging


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


class TurningPrism(staging.Staging):
    """hexagonal prism seen from the front, in perspective: one sixth of a turn every `every` beats of `step` seconds, one photo per side; the side that leaves darkens. anchors = {name: (cx, cy)}"""

    def __init__(s, ns, step=0.5, every=4, anchors=None):
        s.ns, s.step, s.every, s.an = list(ns), step, every, anchors or {}

    dark, glow = (16, 13, 20), (18, 58, 118)  # the night around the prism and the warm halo behind it (BGR)

    def pan(s, i, t, w, h):
        """side i at time t, w x h pixels: here the photo alone, framed on its subject (a look dresses it: frame, paper, frieze)"""
        n = s.ns[i % len(s.ns)]
        a = s.read(n, int(w * 1.3))
        cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
        cx, cy = s.an.get(n, (cx, cy))
        s.check(n, cx, cy, 1.0, w, h)
        return view(a, w, h, cx, cy, 1.0)

    def image(s, t, d, W, H, under=None):
        k = max(0.0, t - 0.25) / (s.step * s.every)
        i = int(k)
        f = k - i
        du = min(0.62, 0.75 / (s.step * s.every))
        f = smooth((f - (1 - du)) / du) if i < len(s.ns) - 1 else 0.0
        i = min(i, len(s.ns) - 1)
        th = f * 60.0
        X = np.linspace(-1, 1, 160)[None]
        Y = np.linspace(-1, 1, 90)[:, None]
        g = np.exp(-(X**2 * 1.2 + Y**2 * 0.9))
        o = _u8(
            cv2.resize(
                (np.array(s.dark, np.float32) + g[..., None] * np.array(s.glow, np.float32)).astype(np.float32),
                (W, H),
                interpolation=cv2.INTER_CUBIC,
            )
        )
        h = 0.985
        w = W / H * h * 0.90
        ap = w / 2 * math.sqrt(3)
        z0 = 3.1
        F = z0  # the front face is at distance z0: it keeps its size
        for j in sorted((-1, 0, 1, 2), key=lambda j: -abs(j * 60 - th)):
            a = math.radians(j * 60 - th)
            if math.cos(a) <= 0.02:
                continue
            if not (0 <= i + j < len(s.ns)) and abs(j * 60 - th) > 61:
                continue
            c, sn = math.cos(a), math.sin(a)
            P = []
            for u in (-w / 2, w / 2):
                x, z = ap * sn + u * c, z0 + ap - (ap * c - u * sn)
                for y in (-h / 2, h / 2):
                    P.append((W / 2 + x * F / z * H, H / 2 + y * F / z * H))
            q = s.pan((i + j) % len(s.ns), t, int(w * H), int(h * H))
            hh, ww = q.shape[:2]
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (0, hh), (ww, 0), (ww, hh)]), np.float32(P))
            im = cv2.warpPerspective(q, M, (W, H), flags=cv2.INTER_LINEAR)
            m = cv2.warpPerspective(np.full((hh, ww), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            paste(o, cv2.convertScaleAbs(im, alpha=0.30 + 0.70 * max(0, c) ** 1.2), m, 0, 0)
        return o
