"""A box with four compartments seen from above: on each beat a lid slides away and uncovers a photo; then the camera dives into the last one, full frame."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.core.photos import framing, view
from atelier.views import staging

_KEPT = {}  # the ground of the box per frame size, and one lid per compartment


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


class LiddedBox(staging.Staging):
    """box with four compartments: on each beat a lid slides away and uncovers a photo; then we dive into the last one, full frame. step = duration of one beat; dive = fraction of the shot at which the dive starts; order = compartments (0-3) in opening order"""

    gold = (92, 178, 226)  # the rule around each compartment (BGR)
    lacquer = (17, 14, 15)

    def ground(s, W, H):
        """the box between its compartments: a float32 image W x H (plain here; a look gives it its matter)"""
        return np.full((H, W, 3), np.array(s.lacquer, np.float32) * 1.2, np.float32)

    def lid(s, c, w, h):
        """the lid of compartment c, w x h pixels, float32 (plain here; a look inlays it)"""
        return np.full((h, w, 3), np.array(s.lacquer, np.float32) * 1.5, np.float32)

    def __init__(s, ns, step=0.6, dive=0.60, order=(0, 3, 1, 2), anchors=None):
        s.ns, s.step, s.pl, s.o, s.an = list(ns), step, dive, order, anchors or {}

    def image(s, t, d, W, H, under=None):
        g = H * 0.030
        cw, ch = (W - 3 * g) / 2, (H - 3 * g) / 2
        e = smooth((t - d * s.pl) / 0.85)
        zf = H / ch * 1.001
        last = s.o[3]
        X = lambda c: g + (c % 2) * (cw + g)
        Y = lambda c: g + (c // 2) * (ch + g)
        fx, fy = X(last) + cw / 2, Y(last) + ch / 2
        z0 = 1 + 0.012 * min(1.0, t / d)
        z = math.exp(math.log(z0) * (1 - e) + math.log(zf) * e)
        v = (z - z0) / (zf - z0) if e > 0 else 0.0
        ox = (1 - v) * (W / 2 - z * W / 2) + v * (W / 2 - z * fx)
        oy = (1 - v) * (H / 2 - z * H / 2) + v * (H / 2 - z * fy)
        k = H / 720
        if ("c", W, H) not in _KEPT:
            _KEPT["c", W, H] = s.ground(W, H)
        o = _KEPT["c", W, H].copy()
        xx = np.arange(W, dtype=np.float32)[None]
        yy = np.arange(H, dtype=np.float32)[:, None]
        o += (np.exp(-(((xx + 0.6 * yy - W * (-0.1 + 1.5 * t / d)) / (0.13 * W)) ** 2)) * 46)[..., None] * np.array((0.7, 0.9, 1.0))
        o = _u8(o)
        for i, c in enumerate(s.o):
            x0, y0, x1, y1 = ox + z * X(c), oy + z * Y(c), ox + z * (X(c) + cw), oy + z * (Y(c) + ch)
            a0, b0, a1, b1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            if a1 <= 0 or b1 <= 0 or a0 >= W or b0 >= H:
                continue
            n = s.ns[i]
            w, h = a1 - a0, b1 - b0
            ou = smooth((t - 0.10 - (i + 1) * s.step) / 0.46)
            f = max(2, int(round(2.2 * k * z)))
            if a0 - f > 0 or a1 + f < W or b0 - f > 0 or b1 + f < H:
                cv2.rectangle(o, (a0 - f, b0 - f), (a1 + f - 1, b1 + f - 1), tuple(float(q) for q in np.array(s.gold) * 0.95), -1)
            if ou > 0:
                a = s.read(n, int(W * 1.4))
                cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
                cx, cy = s.an.get(n, (cx, cy))
                s.check(n, cx, cy, 1.0, w, h)
                p = view(a, w, h, cx, cy, 1.0)
            else:
                p = np.zeros((h, w, 3), np.uint8)
            if ou < 1:
                if _KEPT.get(c, (0, 0))[:2] != (w, h):
                    _KEPT[c] = (w, h, s.lid(c, w, h))  # only one lid kept per compartment
                q = _KEPT[c][2].copy()
                lu = np.exp(-(((np.arange(w)[None] + 0.6 * np.arange(h)[:, None] - w * (-0.4 + 2.2 * ((t + 0.12 * c) / (s.step * 4)))) / (0.12 * w)) ** 2))
                q = _u8(q * (1 + 0.9 * lu[..., None]) + lu[..., None] * 16)
                dx = int(round(w * 1.02 * ou)) * (1 if c % 2 else -1)
                if ou > 0:
                    p = p.astype(np.float32)
                    u = np.arange(w)[None]
                    border = dx if dx > 0 else w + dx
                    dist = (border - u) if dx > 0 else (u - border)
                    p = _u8(p * (1 - 0.62 * np.exp(-np.clip(dist, 0, None) / (18 * k)))[..., None])  # shadow of the lid
                if abs(dx) < w:  # beyond that, the lid has slid out completely
                    if dx >= 0:
                        p[:, dx:] = q[:, : w - dx]
                    else:
                        p[:, : w + dx] = q[:, -dx:]
            u0, v0, u1, v1 = max(0, a0), max(0, b0), min(W, a1), min(H, b1)
            o[v0:v1, u0:u1] = p[v0 - b0 : v1 - b0, u0 - a0 : u1 - a0]
        return o
