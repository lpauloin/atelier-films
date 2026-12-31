"""Views that show another view and add something to it: a label from a given second, a title at the bottom, a caption on each half, a pull-back."""

import cv2
import numpy as np

from atelier.compose import additive
from atelier.compose.easing import smootherstep


class Labelled:
    """A view, and a label laid over it from the second t0 on. A theme gives `label(o, t)`: its place name t seconds after it starts."""

    lead = 0.25

    def __init__(s, view, place, t0, corner="bl"):
        s.v, s.place, s.t0, s.corner = view, place, t0, corner
        s.form = view.form

    def label(s, o, t):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        return s.label(s.v.image(t, d, W, H).copy(), t - s.lead - s.t0)


class TitledBelow:
    """Chapter opening: a view, and a title at the bottom between t0 and t1, over a shade that rises from the bottom; a cord underlines it.

    vi = the title in large type, fr = the line below. A theme gives `plate(vi, fr, H)` -> [h, w, 4] float BGRA, the lettered
    title, and `cord(o, xc, r, y0, y1, shadow, vertical)`.
    """

    shade = (74, 34, 14)  # BGR

    def __init__(s, view, vi, fr, t0=0.7, t1=4.3):
        s.v, s.vi, s.fr, s.t0, s.t1 = view, vi, fr, t0, t1
        s.form = view.form

    def plate(s, vi, fr, H):
        raise NotImplementedError

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        u = t - 0.25
        e = smootherstep((u - s.t0) / 0.5) * smootherstep((s.t1 - u) / 0.4)
        if e <= 0.01:
            return o
        a = s.plate(s.vi, s.fr, H)
        h, w = a.shape[:2]
        y0 = int(0.715 * H)
        x0 = (W - w) // 2
        g = np.clip((np.arange(H) / H - 0.56) / 0.24, 0, 1)[:, None, None] * 0.80 * e
        o = o * (1 - g) + np.float32(s.shade) * 0.55 * g
        k = a[..., 3:] / 255 * e
        o[y0 : y0 + h, x0 : x0 + w] = o[y0 : y0 + h, x0 : x0 + w] * (1 - k) + a[..., :3] * k
        o = np.clip(o, 0, 255).astype(np.uint8)
        q = smootherstep((u - s.t0) / 0.9) * smootherstep((s.t1 + 0.1 - u) / 0.5)
        X = np.arange(W, dtype=np.float32)
        l = q * (w * 0.5 + 0.02 * W)
        return s.cord(o, 0.952 * H + 0.006 * H * np.sin(X / W * 18 + 1.4 * u), 0.0042 * W, int(W / 2 - l), int(W / 2 + l), 0.35, False)


class PulledBack:
    """The view slowly pulls back (scale 1 to k, top edge fixed) from t0 on, during duration seconds, to leave room for a title; plain backgrounds only."""

    def __init__(s, view, t0, duration=1.6, k=0.80):
        s.v, s.t0, s.duration, s.k = view, t0, duration, k
        s.form = view.form

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        z = 1 - (1 - s.k) * smootherstep((t - 0.25 - s.t0) / s.duration)
        return (
            o
            if z > 0.9995
            else cv2.warpAffine(o, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, 0]]), (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        )


class SideCaptions:
    """A view with a glowing caption under each half of the frame (two dates, two names): g on the left, d on the right.

    t0 = second the left caption appears (the right one follows half a second later); hold = seconds they stay. A theme gives
    `word(text, px)` -> mask of the text px pixels high, and may change `light`, `shade` and `lead`.
    """

    lead = 0.25
    light = np.array((255, 248, 236), np.float32)  # BGR
    shade = (34, 14, 4)

    def __init__(s, duel, g, d, t0=0.6, hold=4.2):
        s.v, s.x, s.t0, s.te = duel, (g, d), t0, hold
        s.form = "duel"

    def word(s, text, px):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        u = t - s.lead - s.t0
        for c, m in enumerate(s.x):
            q = s.word(m, round(0.062 * H))
            a = smootherstep((u - 0.5 * c) / 0.5) * smootherstep((s.te - u) / 0.5)
            x = int((0.25 + 0.5 * c) * W - q.shape[1] / 2)
            y = int(0.845 * H)
            if a > 0:
                o = np.ascontiguousarray(additive.soft_shade(o, x, y, x + q.shape[1], y + 0.055 * H, 0.85 * a, s.shade))
                additive.add_light(o, x, y, q.astype(np.float32) / 255 * a, s.light)
        return o
