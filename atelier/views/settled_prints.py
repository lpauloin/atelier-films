"""Framed prints that come down one after the other and settle on a ground (a studded plate, a board), which the camera slowly approaches."""

import cv2
import numpy as np

from atelier.core.photos import paste


class SettledPrints:
    """prints = [(photo, x, y, w, h, arrival in s, zoom, centre)] as fractions of the screen; each print comes down, settles and no longer moves.

    The first item of a print may also be a view with `bare(t, w, h)` and `dc` (seconds already elapsed): a living print.
    colour = colour of the ground, frame = colour of the frames, as the theme understands them. A theme gives
    `ground(W, H)` (a frame it may draw on), `print_of(n, w, h, z, c)` and `framed(make, w, h)` (the framed picture, from a
    photo or from make(w, h)), and `label(o, t)`, its place name.
    """

    def __init__(s, prints, place=None, corner="bl", colour=None, frame=None):
        s.t, s.place, s.corner, s.c, s.cd = prints, place, corner, colour, frame
        s.form = "wall"

    def ground(s, W, H):
        raise NotImplementedError

    def print_of(s, n, w, h, z, c):
        raise NotImplementedError

    def framed(s, make, w, h):
        raise NotImplementedError

    def label(s, o, t):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        t0 = max(0.0, t - 0.25)
        o = s.ground(W, H)
        z = 1 + 0.02 * t0 / max(0.1, d - 0.5)
        for n, x, y, w, h, a, zz, c in s.t:
            u = (t0 - a) / 0.5
            if u <= 0:
                continue
            k = max(0.0, 1 - min(1, u)) ** 2.2
            e = 1 + 0.22 * k
            w1, h1 = round(w * W), round(h * H)
            i = s.framed(lambda p, q: n.bare(t0 - a + n.dc, p, q), w1, h1) if hasattr(n, "dc") else s.print_of(n, w1, h1, zz, c)
            al = min(1.0, u * 4)
            w2, h2 = round(w1 * e), round(h1 * e)
            if k > 0:
                i = cv2.resize(i, (w2, h2), interpolation=cv2.INTER_LINEAR)
            m = np.full((h2, w2), round(255 * al), np.uint8)
            X, Y = round((x + w / 2) * W - w2 / 2), round((y + h / 2) * H - h2 / 2 - 0.10 * H * k)
            sg = W * (0.004 + 0.02 * k)
            p = round(sg * 3)
            om = cv2.GaussianBlur(cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0), (0, 0), sg)
            paste(
                o,
                np.zeros((*om.shape, 3), np.uint8),
                (om * 0.5).astype(np.uint8),
                X - p + round(W * (0.004 + 0.015 * k)),
                Y - p + round(W * (0.006 + 0.03 * k)),
            )
            paste(o, i, m, X, Y)
        if z > 1:
            o = cv2.warpAffine(o, np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]]), (W, H), flags=cv2.INTER_LINEAR)
        return s.label(o, t0) if s.place else o
