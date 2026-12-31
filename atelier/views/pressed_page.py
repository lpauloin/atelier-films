"""Whole photos laid one by one on a page (a herbarium, an album leaf) that a tilted camera drifts over without stopping."""

import functools
import math

import cv2
import numpy as np

from atelier.compose import paste
from atelier.core.engine import D
from atelier.core.photos import photo
from atelier.views import waving_print


@functools.lru_cache(4)
def page_picture(W, H, f, keep=1.0):
    """The picture file f as a page one and a half times the frame; keep < 1 crops the right and the bottom (a watermark in the corner)."""
    a = cv2.imread(f)
    a = a[: int(a.shape[0] * keep), : int(a.shape[1] * keep)]
    return cv2.resize(a, (int(W * 1.5), int(H * 1.5)), interpolation=cv2.INTER_CUBIC)


@functools.lru_cache(12)
def fitted_print(n, h, w):
    """Photo n whole, as large as fits in h x w pixels."""
    a = photo(n, int(max(h, w) * 1.4))
    k = min(h / a.shape[0], w / a.shape[1])
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


@functools.lru_cache(4)
def _plain(colour):
    return np.full((8, 8, 3), colour, np.uint8)


class PressedPage:
    """Whole photos (preferably vertical) on a page, each one lands with its shadow; the camera drifts without stopping.

    ns = the photos, from left to right; gap = seconds between two landings; height = height of a print as a fraction of the
    frame; page = picture file of the page (`default_page` of the theme, inside the film folder, when not given);
    wave > 0: the photo ripples inside its print (see `waving_print.ripple`); direction = -1 turns the camera the other way.
    """

    default_page = None  # e.g. "visuals/herbarium.png"
    page_keep = 1.0  # part of the page picture kept from its top left corner
    border = (242, 249, 251)  # of a print (BGR)

    def __init__(s, ns, gap=0.42, height=0.86, page=None, wave=0.0, direction=1):
        s.ns, s.gap, s.height, s.wave, s.direction = ns, gap, height, wave, direction
        s.page = page or D + "/" + s.default_page
        s.form = "herbarium"

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        d -= 0.5
        u = t / d
        P = page_picture(W, H, s.page, s.page_keep)
        k = len(s.ns)
        L = [fitted_print(n, int(s.height * H * 1.2), int(W * 1.2 * 0.93 / k - 0.03 * W)) for n in s.ns]
        b = 0.016 * H
        wt = [a.shape[1] / 1.2 + 2 * b for a in L]
        g = min(0.05 * W, (W * 0.97 - sum(wt)) / (k + 1))
        x = (W - sum(wt) - g * (k - 1)) / 2
        a = math.radians((-3.2 + 6.4 * u) * s.direction)
        z = 0.985 + 0.05 * u
        f = 2.6  # small rotation around the vertical axis and continuous push in

        def pr(q):
            X, Y = q[0] / H - W / H / 2, q[1] / H - 0.5
            Z = X * math.sin(a) + Y * 0.05
            r = z * f / (f + Z)
            return W / 2 + X * math.cos(a) * r * H, H / 2 + Y * r * H

        F = [(-0.12 * W, -0.12 * H), (1.12 * W, -0.12 * H), (1.12 * W, 1.12 * H), (-0.12 * W, 1.12 * H)]
        o = cv2.warpPerspective(
            P,
            cv2.getPerspectiveTransform(np.float32([[0, 0], [P.shape[1], 0], [P.shape[1], P.shape[0]], [0, P.shape[0]]]), np.float32([pr(q) for q in F])),
            (W, H),
            flags=cv2.INTER_LINEAR,
        )
        for i, im in enumerate(L):
            e = 1 - (1 - min(1.0, max(0.0, (t + 0.08 - i * s.gap) / 0.5))) ** 3
            if e > 0:
                h = im.shape[0] / 1.2 + 2 * b
                cx, cy = x + wt[i] / 2, H / 2 + (1 - e) * 0.16 * H + (0.008 * H if i % 2 else -0.008 * H) * (k > 1)
                r = math.radians((-1.1, 0.8, -0.6)[i % 3] * (k > 1) + (1 - e) * 7)
                c, q = math.cos(r), math.sin(r)
                zz = 1 + 0.14 * (1 - e)
                C = lambda w_, h_: [  # noqa: E731
                    pr((cx + zz * (c * X - q * Y), cy + zz * (q * X + c * Y)))
                    for X, Y in ((-w_ / 2, -h_ / 2), (w_ / 2, -h_ / 2), (w_ / 2, h_ / 2), (-w_ / 2, h_ / 2))
                ]
                im = waving_print.ripple(im, t, s.wave) if s.wave else im
                o = paste.lay_quad(o, _plain(s.border), C(wt[i], h), 0.010 + 0.05 * (1 - e))
                o = paste.lay_quad(o, im, C(wt[i] - 2 * b, h - 2 * b))
            x += wt[i] + g
        return o
