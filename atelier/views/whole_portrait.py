"""An upright portrait shown whole on a wide screen: its sides are extended by its own background, blurred."""

import cv2
import numpy as np

from atelier.grading import dimming
from atelier.views.look_hooks import LookHooks


def widened(a, W, H, x=0.5, margin=1.06, dark=0.62):
    """The upright photo `a` at full height in a frame W x H enlarged by `margin`, its centre at x (fraction of the width).

    The sides are the photo's own edges, heavily blurred, stretched and darkened to `dark`; the photo melts into them
    over 6 % of its width. Nothing of the photo is cut.
    """
    k = H * margin / a.shape[0]
    a = cv2.resize(a, (round(a.shape[1] * k), round(H * margin)), interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    Wc = int(W * margin)
    x0 = int(Wc * x - w / 2)
    b = max(x0, Wc - x0 - w) + 4
    g = cv2.copyMakeBorder(a, 0, 0, b, b, cv2.BORDER_REPLICATE)
    soft = cv2.GaussianBlur(a, (0, 0), H * 0.05)
    side = np.hstack([np.repeat(soft[:, 4:5], b, 1), soft, np.repeat(soft[:, -5:-4], b, 1)])
    fl = cv2.GaussianBlur(side, (0, 0), H * 0.05, sigmaY=H * 0.30).astype(np.float32) * dark
    al = np.zeros(g.shape[:2], np.float32)
    m = int(w * 0.06)
    al[:, b + m : b + w - m] = 1.0
    al = cv2.GaussianBlur(al, (0, 0), m * 0.6)[..., None]
    o = g * al + fl * (1 - al)
    return np.clip(o[:, b - x0 : b - x0 + Wc], 0, 255).astype(np.uint8)


class WholePortrait(LookHooks):
    """Upright portrait shown WHOLE, full screen: the photo takes the full height, its sides are extended by its own background, blurred and darkened.

    Very slow zoom z = (start, end); x = position of the centre of the photo (fraction of the width); the shot fades to
    black during its last `black` seconds (0: no fade).
    """

    def __init__(s, n, black=0.0, x=0.5, z=(1.0, 1.05)):
        s.n, s.black, s.x, s.z = n, black, x, z

    def image(s, t, d, W, H, under=None):
        a = s.remember(("portrait", s.n, s.x, W, H), lambda: s.finish(widened(s.read(s.n, int(H * 2.0)), W, H, s.x)), 2)
        u = min(1.0, t / max(d, 0.1))
        z = (s.z[0] + (s.z[1] - s.z[0]) * u) / 1.06
        h, w = a.shape[:2]
        M = np.float32([[z * 1.06, 0, W / 2 - z * 1.06 * w / 2], [0, z * 1.06, H / 2 - z * 1.06 * h / 2]])
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return dimming.closing_fade(o, t, d, s.black) if s.black else o
