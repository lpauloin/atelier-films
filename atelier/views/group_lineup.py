"""A group photo taken apart: its people drop one by one to their place in front of the set, rebuilt in studs, before the photo comes back."""

import math

import cv2
import numpy as np

from atelier.core.photos import coller
from atelier.views import slow_push
from atelier.wipes import mosaic_flip


class StudLineUp:
    """The people of a group photo drop one by one to their exact place on a set rebuilt in studded bricks, which then becomes the photo again.

    n = photo; masque() -> matte 0..1 of the whole group; traits = broken lines (as fractions of the photo) that separate
    neighbours, from left to right; ordre = order of arrival; pas = seconds between two arrivals; debut = seconds before the
    first; tenue = seconds the photo stays at the end; c, z = centre and zoom of the framing; nx = studs across the frame.
    """

    def __init__(s, n, masque, traits, ordre, pas=0.3, debut=0.5, tenue=2.2, c=None, z=1.0, nx=48):
        s.n, s.m, s.tr, s.o, s.p, s.a, s.te, s.c, s.z, s.nx = n, masque, traits, ordre, pas, debut, tenue, c, z, nx
        s.forme = "alignement"

    def duree(s):
        return s.a + s.p * len(s.o) + 0.5 + 1.0 + s.te

    def _prep(s, W, H):
        if getattr(s, "k", None) == (W, H):
            return
        s.k = (W, H)
        s.ph = slow_push.cut(s.n, W, H, s.z, s.c)
        x, y, w, h = slow_push.cover_window(s.n, W / H, s.z, s.c)
        m0 = s.m()
        hh, ww = m0.shape
        M = np.float32([[W / (w * ww), 0, -x * W / w], [0, H / (h * hh), -y * H / h]])
        m = np.clip(cv2.warpAffine(m0.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA), 0, 1)
        s.L = []
        P = [[((a - x) / w * W, (b - y) / h * H) for a, b in t] for t in s.tr]
        P = [[(-9, -99), (-9, H + 99)]] + [[(t[0][0], -99)] + t + [(t[-1][0], H + 99)] for t in P] + [[(W + 9, -99), (W + 9, H + 99)]]
        for a, b in zip(P, P[1:]):
            q = np.zeros((H, W), np.uint8)
            cv2.fillPoly(q, [np.int32(np.array(a + b[::-1]) * 16)], 255, cv2.LINE_AA, 4)
            q = (cv2.GaussianBlur(q, (0, 0), W / 1900) / 255.0 * m * 255).astype(np.uint8)
            X = np.where(q.max(0) > 25)[0]
            x0, x1 = max(0, X[0] - 4), min(W, X[-1] + 5)
            s.L.append((x0, s.ph[:, x0:x1], q[:, x0:x1]))
        g = cv2.dilate(m, np.ones((round(H * 0.03),) * 2))
        w_ = 1 - g
        f = np.zeros((H, W, 3), np.float32)
        p = np.zeros((H, W), np.float32)
        for sg in (W / 60, W / 18, W / 6):
            q = cv2.GaussianBlur(w_, (0, 0), sg)
            b = cv2.GaussianBlur(s.ph * w_[..., None], (0, 0), sg) / np.maximum(q, 1e-3)[..., None]
            r = np.clip(q * 6, 0, 1) * (1 - p)
            f += b * r[..., None]
            p += r
        f = f / np.maximum(p, 1e-3)[..., None]
        s.fd = s.ph * w_[..., None] + f * g[..., None]
        c = math.ceil(W / s.nx)
        ny = math.ceil(H / c)
        q = cv2.copyMakeBorder(s.fd, 0, ny * c - H, 0, s.nx * c - W, cv2.BORDER_REPLICATE)
        s.br = (
            np.clip(
                cv2.resize(cv2.resize(q, (s.nx, ny), interpolation=cv2.INTER_AREA), (s.nx * c, ny * c), interpolation=cv2.INTER_NEAREST)
                * np.tile(mosaic_flip.stud_relief(c), (ny, s.nx))[..., None],
                0,
                255,
            )[:H, :W]
        ).astype(np.uint8)

    def image(s, t, d, W, H, dessous=None):
        s._prep(W, H)
        t = max(0.0, t - 0.25)
        T1 = s.a + s.p * len(s.o) + 0.5
        o = s.br.copy()
        if t >= T1:
            e = (t - T1) / 1.0
            if e >= 1:
                return s.ph
            o = mosaic_flip.studs(o, s.ph, e, s.nx)  # the people stay sharp in front of the wave
            for x0, i, m in s.L:
                coller(o, i, m, x0, 0)
            return o
        for r, i in enumerate(s.o):
            u = (t - s.a - r * s.p) / 0.5
            if u <= 0:
                continue
            x0, im, m = s.L[i]
            y = -(1 - u / 0.62) * (1 + u / 0.62) * H * 1.05 if u < 0.62 else -H * 0.035 * math.sin(math.pi * (u - 0.62) / 0.38) if u < 1 else 0
            coller(o, im, m, x0, round(y))
        return o

    def base(s, W, H):
        return None
