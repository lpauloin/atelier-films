"""A whole print that turns slowly on a patterned ground."""

import math

import cv2
import numpy as np

from atelier.core import engine, photos
from atelier.core.engine import smooth, ease_out


class WhirlingPrint:
    """The photo, whole in its frame, slowly turns on a large patterned ground, pulsing with the music; nobody is cut.

    step = the beat; turns = number of turns; hauteur = height of the print (fraction of the frame). A look gives
    `pattern(w, h)` (the ground, a little larger than the frame), `print_of(H)` (the framed photo) and `label(o, t, re)`.
    """

    dim = 0.62  # the ground is darkened to this

    def __init__(s, n, step=0.6, turns=1.0, height=0.56, tr=None, fr=None):
        s.n, s.step, s.turns, s.hh, s.tr, s.fr = n, step, turns, height, tr, fr

    def pattern(s, w, h):
        raise NotImplementedError

    def print_of(s, H):
        raise NotImplementedError

    def label(s, o, t, re):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        K = s.pattern(int(W * 1.3), int(H * 1.3))
        o = cv2.convertScaleAbs(engine.zoomed(K[int(H * 0.15) : int(H * 0.15) + H, int(W * 0.15) : int(W * 0.15) + W], 1.02 + 0.05 * u), alpha=s.dim)
        a = s.print_of(H)
        h, w = a.shape[:2]
        ang = -360 * s.turns * engine._ease_in_out(u)
        k = 1 + 0.05 * abs(math.sin(t / s.step * math.pi))
        e = ease_out(t / 0.5, 3)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k * (0.6 + 0.4 * e) * (1 + 0.45 * smooth((u - 0.86) / 0.14)))
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        al = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
        sh = cv2.GaussianBlur(cv2.warpAffine(np.full((h, w), 255, np.uint8), M + np.float32([[0, 0, H * 0.008], [0, 0, H * 0.018]]), (W, H)), (0, 0), H * 0.016)
        o = (o * (1 - 0.55 * sh[..., None].astype(np.float32) / 255)).astype(np.uint8)
        photos.paste(o, cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR), al, 0, 0)
        return s.label(o, t, d - t)
