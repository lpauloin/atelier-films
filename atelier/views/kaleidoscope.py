"""A true three-mirror kaleidoscope: one photo folds up into it, turns, and unfolds into another."""

import math

import cv2
import numpy as np

from atelier.compose.easing import smootherstep
from atelier.core.photos import photo


class Kaleidoscope:
    """Photo a folds up into a kaleidoscope and unfolds into photo b.

    Every point is folded back into an equilateral triangle by reflections. At first the triangle is larger than the screen
    (photo a intact), it shrinks and turns, then grows again on photo b. blended = a round image blended in the middle;
    smallest = side of the triangle at its smallest, in frame heights. A theme gives `still(n)`: the full-frame view of a photo
    (an object with `bare(u, W, H)`), so that the shot starts and ends exactly on its neighbours.
    """

    def __init__(s, a, b, blended=None, smallest=0.30):
        s.a, s.b, s.m, s.p = s.still(a), s.still(b), blended, smallest
        s.ns = [a, b]
        s.form = "kaleido"

    def still(s, n):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        u = min(1.0, max(0.0, (t - 0.25) / (d - 0.5)))
        q = smootherstep(u / 0.30) * smootherstep((1 - u) / 0.30)
        G = 5.0
        ec = (s.p / G) ** q
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        x = (x - W / 2) / H
        y = (y - H / 2) / H
        r = math.radians(50 * (u - 0.5)) * q
        c, k = math.cos(r), math.sin(r)
        X, Y = (c * x - k * y) / ec, (k * x + c * y) / ec  # G: side of the triangle, larger than the screen
        ri = G / (2 * math.sqrt(3))
        nb = np.zeros((H, W), np.float32)
        N = [(0.0, 1.0), (math.sqrt(3) / 2, -0.5), (-math.sqrt(3) / 2, -0.5)]
        for _ in range(14):
            n0 = 0
            for a, b in N:
                e = X * a + Y * b - ri
                m = e > 0
                X = np.where(m, X - 2 * e * a, X)
                Y = np.where(m, Y - 2 * e * b, Y)
                nb += m
                n0 += int(m.sum())
            if not n0:
                break
        v = 2 * math.pi * (u - 0.5) * 0.55 * q
        c, k = math.cos(v), math.sin(v)
        g = 1 + (0.60 / G * 1.0 - 1) * q
        X, Y = (c * X - k * Y) * g, (k * X + c * Y) * g
        X += 0.34 * q * math.sin(4.2 * u)
        Y += 0.14 * q * math.cos(5.1 * u)
        mx, my = (X * H + W / 2).astype(np.float32), (Y * H + H / 2).astype(np.float32)
        f = lambda i: cv2.remap(i, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)  # noqa: E731
        P = [s.a.bare(0.0, W, H)]
        if s.m:
            M = photo(s.m, W)
            h = int(M.shape[1] * H / W)
            y0 = (M.shape[0] - h) // 2
            P.append(cv2.resize(M[y0 : y0 + h], (W, H)))
        P.append(s.b.bare(0.0, W, H))
        e = smootherstep((u - 0.22) / 0.56) * (len(P) - 1)
        i = min(len(P) - 2, int(e))
        w = smootherstep((e - i - 0.2) / 0.6)
        o = f(P[i]) if w < 1 else f(P[i + 1])
        if 0 < w < 1:
            o = cv2.addWeighted(o, 1 - w, f(P[i + 1]), w, 0)
        return o if q < 0.001 else np.clip(o.astype(np.float32) * (1 - q * np.minimum(0.30, nb * 0.022))[..., None], 0, 255).astype(np.uint8)
