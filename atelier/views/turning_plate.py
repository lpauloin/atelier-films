"""A photo cut as a disc that turns by one notch per beat inside a decorated rim."""

import math

import cv2
import numpy as np

from atelier.core.photos import IDX, paste
from atelier.framing import window
from atelier.views.look_hooks import LookHooks


class TurningPlate(LookHooks):
    """A circle of heads turns like a potter's wheel: the photo is a disc inside a plate (coloured rim, beads, fine lines) that turns by `notch` degrees per beat.

    c = centre of the disc (fractions of the photo), r = its radius (fraction of the height of the photo); taille = radius
    of the plate on screen (fraction of the height); a notch every `every` beats of `step` seconds; direction = -1 turns the
    other way. The look gives the colours and `frieze(w, h)`, the band laid at the top and (upside down) at the bottom.
    """

    rim, beads, lines = (146, 132, 8), (250, 250, 250), (38, 26, 200)  # BGR
    caption_at = dict(x=0.035, y=0.06, T=0.060)

    def __init__(s, n, c=(0.5, 0.5), r=0.48, step=0.6, every=1, notch=60.0, tr=None, fr=None, direction=1, size=0.43):
        s.n, s.c, s.r, s.step, s.every, s.notch, s.tr, s.fr, s.direction, s.size = n, c, r, step, every, notch, tr, fr, direction, size

    def frieze(s, w, h):
        """the band of the look, w x h (None: no band)"""
        return None

    def outside(s, box):
        """called with each face (x, y, w, h, fractions of the photo) whose head, hair included, leaves the disc"""

    def _prep(s, W, H):
        def maker():
            a = s.read(s.n, window.read_size(W, H))
            h, w = a.shape[:2]
            R = int(H * s.size)
            rr = s.r * h
            cx, cy = s.c[0] * w, s.c[1] * h
            M = np.float32([[R / rr, 0, R - cx * R / rr], [0, R / rr, R - cy * R / rr]])
            dq = s.finish(cv2.warpAffine(a, M, (2 * R, 2 * R), flags=cv2.INTER_AREA if R < rr else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
            for b in IDX.get(s.n, {}).get("faces") or []:
                for px, py in (
                    (b[0] - 0.1 * b[2], b[1] - 0.3 * b[3]),
                    (b[0] + 1.1 * b[2], b[1] - 0.3 * b[3]),
                    (b[0] - 0.1 * b[2], b[1] + 1.1 * b[3]),
                    (b[0] + 1.1 * b[2], b[1] + 1.1 * b[3]),
                ):
                    if math.hypot(px * w - cx, py * h - cy) > rr * 0.995:
                        s.outside(b)
            m = np.zeros((2 * R, 2 * R), np.uint8)
            cv2.circle(m, (R, R), R - 2, 255, -1, cv2.LINE_AA)
            background = cv2.convertScaleAbs(s.backdrop(s.n, W, H, 0.55, 9)).astype(np.float32)
            y, x = np.mgrid[0:H, 0:W].astype(np.float32)
            background *= np.clip(1.15 - np.hypot((x - W / 2) / W, (y - H / 2) / H) * 1.1, 0.35, 1.0)[..., None]
            background = np.clip(background, 0, 255).astype(np.uint8)
            hk = int(H * 0.034)
            kb = s.frieze(W, hk)
            if kb is not None:
                background[int(H * 0.012) : int(H * 0.012) + hk] = kb
                background[H - int(H * 0.012) - hk : H - int(H * 0.012)] = kb[::-1]
            return dq, m, background, R

        return s.remember(("turn", s.n, s.c, s.r, s.size, W, H), maker)

    def angle(s, tb):
        """the angle of the plate, in degrees, tb seconds after the first beat"""
        P_ = s.step * s.every
        i = int(max(0.0, tb) / P_)
        v = max(0.0, tb) - i * P_
        e = min(1.0, v / 0.26)
        e = 1 - (1 - e) ** 3 * (1 + 2.2 * e)  # starts fast, overshoots a little and comes back
        return s.direction * s.notch * (i - 1 + e) if tb > 0 else -s.direction * s.notch

    def image(s, t, d, W, H, under=None):
        dq, m, background, R = s._prep(W, H)
        tb = t - 0.25
        ang = s.angle(tb)
        P_ = s.step * s.every
        v = (max(0.0, tb) % P_) / P_
        o = background.copy()
        k = 1 + 0.035 * max(0.0, 1 - v * 3)
        M = cv2.getRotationMatrix2D((R, R), ang, k)
        M[0, 2] += W / 2 - R
        M[1, 2] += H / 2 - R
        cw = cv2.warpAffine(dq, M, (W, H), flags=cv2.INTER_LINEAR)
        mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        sh = cv2.GaussianBlur(cv2.warpAffine(m, M + np.float32([[0, 0, 0], [0, 0, H * 0.02]]), (W, H)), (0, 0), H * 0.03)
        paste(o, np.zeros_like(o), cv2.convertScaleAbs(sh, alpha=0.7), 0, 0)
        paste(o, cw, mw, 0, 0)
        c = (W // 2, H // 2)
        Rk = R * k
        cv2.circle(o, c, int(Rk + H * 0.020), s.beads, int(H * 0.040), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk + H * 0.020), s.rim, int(H * 0.028), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk + H * 0.041), s.lines, max(2, int(H * 0.006)), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk - H * 0.001), s.lines, max(2, int(H * 0.005)), cv2.LINE_AA)
        for j in range(36):
            aa = math.radians(j * 10 - ang)
            cv2.circle(
                o, (int(c[0] + (Rk + H * 0.020) * math.cos(aa)), int(c[1] + (Rk + H * 0.020) * math.sin(aa))), max(2, int(H * 0.0065)), s.beads, -1, cv2.LINE_AA
            )
        if s.tr or s.fr:
            s.caption(o, tb - 0.1, d - t - 0.25, **s.caption_at)
        return o
