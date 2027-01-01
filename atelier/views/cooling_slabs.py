"""Whole photos as slabs of basalt: each one arrives glowing and cools into a photo, and the joints between them stay cracks where lava glows.

CoolingSlabs(*names, gap, joint)    the view, for 2 to 4 photos
whole_layout(R, W, H, joint)        where k photos of aspect ratios R go, none of them cropped
"""

import math

import cv2
import numpy as np

from atelier.core import photos
from atelier.core.engine import smooth
from atelier.grading import fire_colours
from atelier.wipes.fire import flame_field


def whole_layout(R, W, H, joint):
    """Place k photos of ratios R (width / height) without cropping any: -> [(x, y, w, h)] in pixels. One row up to two photos, a large one and a column of two for three, two rows for four."""
    k = len(R)
    j = joint
    if k == 1:
        C = [(0, 0, R[0], 1.0)]
    elif k == 2:
        C = [(0, 0, R[0], 1.0), (R[0] + j, 0, R[1], 1.0)]
    elif k == 3:
        wr = (1.0 - j) / (1 / R[1] + 1 / R[2])
        C = [(0, 0, R[0], 1.0), (R[0] + j, 0, wr, wr / R[1]), (R[0] + j, wr / R[1] + j, wr, wr / R[2])]
    else:
        h1 = 1.0
        w = R[0] + R[1] + j
        h2 = (w - j) / (R[2] + R[3])
        C = [(0, 0, R[0], h1), (R[0] + j, 0, R[1], h1), (0, h1 + j, R[2] * h2, h2), (R[2] * h2 + j, h1 + j, R[3] * h2, h2)]
    tw = max(c[0] + c[2] for c in C)
    th = max(c[1] + c[3] for c in C)
    s = min(W * 0.955 / tw, H * 0.925 / th)
    ox, oy = (W - tw * s) / 2, (H - th * s) / 2
    return [(int(ox + c[0] * s), int(oy + c[1] * s), int(c[2] * s), int(c[3] * s)) for c in C]


class CoolingSlabs:
    """2 to 4 whole photos; each arrives incandescent and cools into a photo, one after the other (gap, in seconds); joint = width of the cracks, fraction of the height of a row."""

    def __init__(s, *names, gap=0.14, joint=0.022):
        s.names, s.gap, s.joint = names, gap, joint

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        A = [photos.photo(n, int(W * 0.8)) for n in s.names]
        C = whole_layout([a.shape[1] / a.shape[0] for a in A], W, H, s.joint * W / H if len(A) > 3 else s.joint)
        z = 1.0 + 0.022 * min(1.0, t / d)
        o = np.zeros((H, W, 3), np.float32)
        M = np.zeros((H, W), np.float32)
        o[:] = (9, 8, 8)
        for i, (a, (x, y, w, h)) in enumerate(zip(A, C)):
            cx, cy = W / 2, H / 2
            x0, y0, x1, y1 = [int(round(v)) for v in (cx + (x - cx) * z, cy + (y - cy) * z, cx + (x + w - cx) * z, cy + (y + h - cy) * z)]
            X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if X1 <= X0 or Y1 <= Y0:
                continue
            im = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0].astype(np.float32)
            e = min(1.0, max(0.0, (t - 0.05 - s.gap * i) / 0.7))
            M[Y0:Y1, X0:X1] = 1
            if e <= 0:
                o[Y0:Y1, X0:X1] = (9, 8, 8)
                continue
            ch = math.exp(-e * 4.2)
            lu = im.mean(2) / 255
            lava = fire_colours.EMBER[
                (np.clip(lu, 0, 1) ** 0.85 * 880).astype(np.int32)
            ]  # still burning: the photo in ember colours, never brighter than itself
            o[Y0:Y1, X0:X1] = (im * (1 - ch) + lava * ch) * smooth(e * 2.2)
        f = cv2.GaussianBlur(M, (0, 0), W / 300)
        border = np.clip(1 - np.abs(f - 0.5) * 2.2, 0, 1) * (1 - M)  # the joints between the slabs
        r = flame_field(W, H, 9)
        pu = 0.75 + 0.25 * math.sin(t * 2.3)
        vein = np.clip((r - 0.42) * 6, 0, 1) * np.clip(cv2.GaussianBlur(M, (0, 0), W / 60) * 2.2 - 0.15, 0, 1) * (1 - M)
        al = min(1.0, max(0.0, (t + 0.1) / 0.5))
        glow = np.float32((14, 70, 215)) * (border * 0.9 * pu)[..., None] + np.float32((60, 170, 255)) * (vein * border * 1.4)[..., None]
        o += (glow + np.float32((6, 20, 70)) * (vein * 0.8)[..., None]) * al
        return np.clip(o, 0, 255).astype(np.uint8)
