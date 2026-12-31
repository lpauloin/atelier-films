"""Title cards laid over a photo: plates that snap in, one after the other, and a frieze that grows."""

import cv2
import numpy as np

from atelier.core.engine import ease_out
from atelier.text import plates
from atelier.views.look_hooks import LookHooks


class PlateTitle(LookHooks):
    """Day card over a slowly moving photo: a small plate (the day), the name very large on its plate, which snaps in slightly too big and settles, its translation, then a frieze.

    word = the name (written by `upper`), fr = its translation, n = the photo (anchor, z: its framing), day = the small
    plate above; y = height of the big plate, T = its text size (fractions of the height; reduced until the plate fits
    in 86 % of the width); step = seconds of a beat: the translation comes one beat after the name, the frieze half a beat
    later. The look gives the colours, the fonts, `upper(text)` and `frieze(w, h)`.
    """

    main, second, ink = (38, 26, 200), (146, 132, 8), (250, 250, 250)  # plate of the name, plates of the day and the translation, letters (BGR)
    big_font, small_font = "big", "demi"

    def __init__(s, word, fr, n, day=None, anchor=None, z=(1.0, 1.07), y=0.36, T=0.17, step=0.6):
        s.word, s.fr, s.n, s.day, s.anchor, s.z, s.y, s.T, s.step = word, fr, n, day, anchor, z, y, T, step

    def upper(s, text):
        return text.upper()

    def frieze(s, w, h):
        """the band of the look, w x h (None: no band)"""
        return None

    def plate(s, o, text, x, y, T, font, colour, e=1.0, a=1.0, centre=False, opa=0.94):
        return plates.colour_plate(o, text, x, y, T, font, colour, s.ink, e, a, centre, opa)

    def plate_size(s, text, T, font, H):
        return plates.colour_plate_size(text, T, font, H)

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        tb = t - 0.25
        re = d - t - 0.25
        a = min(1.0, max(0.0, re / 0.3))
        o = s.finish(s.crop(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * u, s.anchor, "Title"))
        word = s.upper(s.word)
        T = s.T
        while s.plate_size(word, T, s.big_font, H)[0] > W * 0.86:
            T *= 0.95
        y = s.y
        if s.day:
            s.plate(o, s.day, 0.5, y - 0.085, 0.050, s.small_font, s.second, ease_out((tb - 0.05) / 0.3, 3), a, True)
        e = ease_out(tb / 0.22, 3)
        if e > 0:  # the big word snaps in: it arrives slightly too large and settles
            w, h = s.plate_size(word, T, s.big_font, H)
            plate_patch = np.zeros((h + 8, w + 8, 3), np.uint8)
            m = np.zeros((h + 8, w + 8, 3), np.uint8)
            s.plate(plate_patch, word, 4 / (w + 8), 4 / (h + 8), T * H / (h + 8), s.big_font, s.main, 1.0, 1.0, False, 1.0)
            cv2.rectangle(m, (4, 4), (4 + w - 1, 4 + h - 1), (255, 255, 255), -1)
            k = 1 + 0.5 * (1 - e)
            M = np.float32([[k, 0, W / 2 - k * (w + 8) / 2], [0, k, y * H + h / 2 - k * (h + 8) / 2]])
            cw = cv2.warpAffine(plate_patch, M, (W, H), flags=cv2.INTER_LINEAR)
            mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255 * (0.96 * a * min(1.0, e * 1.5))
            o = (o * (1 - mw) + cw * mw).astype(np.uint8)
            y2 = y + h / H + 0.012
            if s.fr:
                w2, h2 = s.plate(o, s.fr, 0.5, y2, T * 0.40 if T < 0.12 else 0.066, s.small_font, s.second, ease_out((tb - s.step) / 0.3, 3), a, True)
                y2 += h2 / H + 0.014
            ek = ease_out((tb - s.step * 1.5) / 0.5, 3)
            if ek > 0:
                hk = int(H * 0.030)
                wk = int(W * 0.30 * ek) // 2 * 2
                if wk > hk:
                    kb = s.frieze(int(W * 0.30), hk)
                    if kb is not None:
                        kb = kb[:, :wk]
                        x0 = W // 2 - wk // 2
                        y0 = int(y2 * H)
                        o[y0 : y0 + hk, x0 : x0 + wk] = (o[y0 : y0 + hk, x0 : x0 + wk] * (1 - a) + kb * a).astype(np.uint8)
        return o
