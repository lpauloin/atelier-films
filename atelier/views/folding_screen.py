"""A folding screen that unfolds in front of the camera: one whole upright photo per leaf, a gleam running over the leaves, their reflection on the floor."""

import math

import cv2
import numpy as np

from atelier.core.engine import ease_out
from atelier.core.photos import paste
from atelier.views import staging


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


class FoldingScreen(staging.Staging):
    """two to four whole vertical photos on the leaves of a folding screen that unfolds in front of us; a gleam runs over the leaves"""

    wall, glow = (16, 14, 34), (22, 26, 104)  # the dark wall behind the screen and the warm light on it (BGR)
    border = (22, 18, 20)  # of a plain leaf

    def leaf(s, n, h):
        """one leaf h pixels high: the whole photo `n` in a plain frame (a look draws its own: lacquer, gilding, friezes)"""
        b = int(h * 0.022)
        a = s.read(n, int(h * 1.5))
        a = cv2.resize(a, (int(a.shape[1] * (h - 2 * b) / a.shape[0]), h - 2 * b), interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT, value=s.border)

    def __init__(s, ns, duration=1.3):
        s.ns, s.duration = list(ns), duration

    def image(s, t, d, W, H, under=None):
        e = ease_out((t - 0.1) / s.duration, 3)
        a = math.radians(80 - 63 * e - 3 * min(1.0, t / d))
        R = [s.leaf(n, int(H * 1.0)) for n in s.ns]
        L = [r.shape[1] / r.shape[0] for r in R]
        F = 2.6
        c = math.cos(math.radians(17))
        scale = min(0.90, 0.95 * W / H / (sum(L) * c))
        J = [np.array((0.0, 0.0))]
        for i, l in enumerate(L):
            sg = 1 if i % 2 == 0 else -1
            J.append(J[-1] + np.array((l * math.cos(a), sg * l * math.sin(a))) * scale)
        J = np.array(J)
        J[:, 0] -= (J[0, 0] + J[-1, 0]) / 2
        J[:, 1] -= J[:, 1].min()
        yb = 0.952
        X = np.linspace(-1, 1, 160)[None]
        Y = np.linspace(0, 1, 90)[:, None]
        wall = np.exp(-(X**2 * 1.3 + (Y - 0.4) ** 2 * 2.5))
        f = np.array(s.wall, np.float32) + wall[..., None] * np.array(s.glow, np.float32)
        o = _u8(cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC))
        ground = int(H * 0.90)
        o[ground:] = (o[ground:] * 0.55).astype(np.uint8)
        pr = lambda x, y, z: (W / 2 + x * F / (F + z) * H, H * 0.5 + (y - 0.5) * F / (F + z) * H)
        for i in sorted(range(len(R)), key=lambda i: -(J[i, 1] + J[i + 1, 1])):
            r = R[i]
            h, w = r.shape[:2]
            (x0, z0), (x1, z1) = J[i], J[i + 1]
            sg = 1 if i % 2 == 0 else -1
            P = [pr(x0, yb - scale, z0), pr(x1, yb - scale, z1), pr(x1, yb, z1), pr(x0, yb, z0)]
            if P[1][0] - P[0][0] < 2:
                continue
            u = np.linspace(0, 1, 60)[None]
            v = np.linspace(0, 1, 60)[:, None]
            pos = -0.6 + 2.6 * ((t / d) * 1.1) - i * 0.35
            lu = np.exp(-(((u + 0.35 * v - pos) / 0.16) ** 2))
            lum = 0.86 + 0.14 * c + (-0.13 if sg > 0 else 0.05) * min(1, math.sin(a) * 2)
            q = r.astype(np.float32) * lum + cv2.resize(lu.astype(np.float32), (w, h))[..., None] * 26
            q = _u8(q)
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(P))
            im = cv2.warpPerspective(q, M, (W, H), flags=cv2.INTER_AREA)
            m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            Pr = [pr(x0, yb + scale, z0), pr(x1, yb + scale, z1), pr(x1, yb, z1), pr(x0, yb, z0)]
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(Pr))
            ir = cv2.warpPerspective(q, M, (W, H))
            mr = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
            paste(o, cv2.GaussianBlur(ir, (0, 0), H * 0.004), cv2.convertScaleAbs(mr, alpha=0.38), 0, 0)
            paste(o, im, m, 0, 0)
        return o
