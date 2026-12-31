"""Whole photos standing side by side on a dark, blurred backdrop."""

import cv2
import numpy as np

from atelier.core.engine import ease_out
from atelier.core import photos


def backdrop(n, W, H, light=0.38):
    """The photo `n` blurred beyond recognition and darkened to `light`: a backdrop in its colours, W x H."""
    f = cv2.resize(cv2.GaussianBlur(cv2.resize(photos.photo(n, int(W * 0.7)), (160, 90)), (0, 0), 14), (W, H), interpolation=cv2.INTER_CUBIC)
    return (f * light).astype(np.uint8)


class SideBySide:
    """Whole vertical photos, side by side, rising one after the other over the blurred first one.

    ns = the photos, from left to right; debut = seconds already elapsed when the shot starts. `background` is kept for the
    montages that give it: the backdrop is always the first photo.
    """

    gap = 0.012  # between two photos, fraction of the width
    stagger = 0.16  # seconds between two rises

    def __init__(s, *ns, background=(18, 16, 15), start=0.0):
        s.ns, s.background, s.start = ns, background, start

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        t += s.start
        o = np.empty((H, W, 3), np.uint8)
        o[:] = backdrop(s.ns[0], W, H)
        k = len(s.ns)
        g = s.gap * W
        A = [photos.photo(n, int(H * 1.1)) for n in s.ns]
        r = [a.shape[1] / a.shape[0] for a in A]
        h = min(H * 0.94, (W * 0.97 - g * (k - 1)) / sum(r))
        X = (W - h * sum(r) - g * (k - 1)) / 2
        for i, (a, q) in enumerate(zip(A, r)):
            e = ease_out((t - 0.05 - s.stagger * i) / 0.8, 3)
            w = int(h * q)
            im = cv2.resize(a, (w, int(h)), interpolation=cv2.INTER_AREA)
            y = int((H - h) / 2 + (1 - e) * H * 0.98)
            y1 = min(H, y + int(h))
            if y1 > y:
                o[y:y1, int(X) : int(X) + w] = im[: y1 - y]
            X += w + g
        return o
