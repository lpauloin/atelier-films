"""A subject brought out of its setting: the subject stays sharp, the setting softens and darkens behind it.

Both views need the cut-out mask of the photo (work/masks/<n>.png, made by the sorting tools).

    LiftedSubject   two layers: the softened setting moves forward slowly, the cut-out subject a little faster
    SharpSubject    one layer, a clean tracking move that keeps the whole subject in frame; only the sharpness and
                    the light separate it from its setting (no layer slides: no halo, no hole around it)
"""

import functools
import os

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import engine
from atelier.core.engine import D, ease_out
from atelier.core.photos import framing, photo


def cover(a, W, H, px, py, cx, cy, z):
    """Scale and offsets (S, tx, ty) that show image `a` filling W x H at zoom z with its point (cx, cy) at (px, py) of the frame, as far as its edges allow."""
    h, w = a.shape[:2]
    S = max(W / w, H / h) * z
    tx = min(0, max(W - S * w, px * W - S * cx * w))
    ty = min(0, max(H - S * h, py * H - S * cy * h))
    return S, tx, ty


@functools.lru_cache(6)
def soft_setting(n, L):
    """Photo `n` read at long side L: -> (the photo blurred and slightly darkened, its cut-out mask with a soft edge)."""
    a = photo(n, L)
    m = cv2.imread(f"{D}/work/masks/{n}.png", 0)
    m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), L / 2200)
    f = cv2.GaussianBlur(a, (0, 0), L / 520)
    return cv2.convertScaleAbs(f, alpha=0.80), m


class LiftedSubject:
    """The subject stands out from its setting: setting softened and darkened, the subject moves forward slightly faster than it.

    z = (start, end) zoom, capped so that no face is cropped unless `anchor` = (cx, cy) forces the centre; step = seconds
    of a beat (a small punch on the first beat of each bar). name, subtitle, said, side, bottom, k are for the look:
    `finish(o)` grades the frame, `caption(o, t, d)` writes on it.
    """

    def __init__(s, n, name=None, subtitle=None, said=None, z=(1.02, 1.07), k=0.85, step=None, side="l", anchor=None, bottom=False):
        s.bottom = bottom
        s.n, s.name, s.subtitle, s.said, s.z, s.k, s.step, s.side, s.anchor = n, name, subtitle, said, z, k, step, side, anchor

    def finish(s, o):
        return o

    def caption(s, o, t, d):
        return o

    def punch(s, t):
        return easing.beat_punch(t, s.step)

    def setting(s, n, L):
        return soft_setting(n, L)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        L = int(max(W, H) * 1.5)
        a = photo(s.n, L)
        f, m = s.setting(s.n, L)
        u = min(1.0, t / max(d, 0.1))
        b = s.punch(t)
        h, w = a.shape[:2]
        cx, cy, zm = framing(s.n, w / h)
        z0, z1 = min(s.z[0], zm / 1.03), min(s.z[1], zm / 1.03)
        z0, z1 = max(1.0, z0), max(1.0, z1)
        if s.anchor:
            cx, cy = s.anchor
            z0, z1 = s.z
        zb = z0 + (z1 - z0) * u * 0.55
        zf = (z0 + (z1 - z0) * u + 0.010 * b) * 1.012
        Sb, tx, ty = cover(a, W, H, 0.5, 0.5, cx, cy, zb)
        o = cv2.warpAffine(f, np.float32([[Sb, 0, tx], [0, Sb, ty]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Sf = Sb * zf / zb
        X, Y = Sb * cx * w + tx, Sb * cy * h + ty
        M = np.float32([[Sf, 0, X - Sf * cx * w], [0, Sf, Y - Sf * cy * h]])
        fg = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
        al = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        o = s.finish(engine.overlay(o, fg, al))
        if b > 0.02:
            o = cv2.convertScaleAbs(o, alpha=1 + 0.05 * b)
        return s.caption(o, t, d)


@functools.lru_cache(8)
def soft_mask(n, w, h):
    """The cut-out mask of photo `n` at w x h, slightly swollen and with a soft edge; None when the photo has no mask."""
    m = cv2.imread(f"{D}/work/masks/{n}.png", 0)
    if m is None:
        return None
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.dilate(m, np.ones((int(w * 0.004) | 1,) * 2, np.uint8))
    return cv2.GaussianBlur(m, (0, 0), w * 0.006)


def _name(n):
    """the photo name behind a path or a name"""
    return os.path.splitext(os.path.basename(str(n)))[0]


class SharpSubject(engine.Slide):
    """A subject featured WITHOUT moving it: it stays sharp, the background softens and darkens a little (depth of field), clean tracking move.

    No layers sliding over one another: no halo and no hole around the subject. Same arguments as `engine.Slide`.
    """

    def windows(s, ar, R):
        """the WHOLE subject stays in the frame from start to finish: it starts from the widest view and moves towards the subject without ever cutting it"""
        m = cv2.imread(f"{D}/work/masks/{_name(s.n)}.png", 0)
        lm = min(1.0, R / ar)
        hf = lambda l: l * ar / R  # noqa: E731, E741
        if m is None:
            return engine.Slide.windows(s, ar, R)
        ys, xs = np.where(m > 128)
        H0, W0 = m.shape
        x0, x1, y0, y1 = xs.min() / W0, xs.max() / W0, ys.min() / H0, ys.max() / H0
        mg = 0.05
        bw, bh = x1 - x0 + 2 * mg, y1 - y0 + 2 * mg

        def visible_window(l):  # noqa: E741
            x = min(max((x0 + x1) / 2 - l / 2, 0.0), 1 - l)
            y = min(max((y0 + y1) / 2 - hf(l) / 2, 0.0), 1 - hf(l))
            return (x, y, l)

        l1 = min(lm, max(lm * 0.80, bw, bh * R / ar))
        l0 = min(lm, l1 * 1.14)
        A, B = visible_window(l0), visible_window(l1)
        if l0 - l1 < 0.02 * lm:
            A, B = visible_window(lm), visible_window(lm * 0.97)  # the subject already fills the image: just a slight breath
        return (A, B) if s.direction != "back" else (B, A)

    def image(s, t, d, W, H, under=None):
        a = engine._layers(s.base(W, H))[0]
        h, w = a.shape[:2]
        A, B = s.windows(w / h, W / H)
        u = min(1.0, t / max(d, 0.1))
        q = engine._ease_in_out(u) if d > 3.2 else 0.72 * ease_out(u, 2.6) + 0.28 * u
        x, y, l = (A[i] + (B[i] - A[i]) * q for i in range(3))  # noqa: E741
        S = W / (l * w)
        M = np.float32([[S, 0, -x * w * S], [0, S, -y * h * S]])
        fl = cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR
        o = cv2.warpAffine(a, M, (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        m = soft_mask(_name(s.n), w, h)
        if m is None:
            return o
        k = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255
        e = min(1.0, t / 0.8)  # the effect sets in gently
        f = cv2.GaussianBlur(o, (0, 0), W * 0.0045)
        f = cv2.convertScaleAbs(f, alpha=0.86, beta=0)
        return (o * (k + (1 - k) * (1 - e)) + f * ((1 - k) * e)).astype(np.uint8)
