"""Two stories mirrored on either side of a water line: one row of photos above, the other as a rippled reflection below; the water turns over and they swap."""

import math

import cv2
import numpy as np

from atelier.compose import additive
from atelier.compose.easing import smootherstep
from atelier.core.photos import photo
from atelier.framing import window
from atelier.views import clip_view, slow_push


def photo_row(ns, W, h, serre=0.012):
    """A row of photos of the same height h, centred; ns = [name or (name, aspect ratio, centre)] -> (BGR image, coverage 0..1) of width W; serre = gap as a fraction of W."""
    L = []
    for q in ns:
        n, ap, c = q if isinstance(q, tuple) else (q, None, None)
        L.append([n, ap or window.aspect(n), c or (0.5, 0.5)])
    g = serre * W
    lp = sum(x[1] for x in L) * h + g * (len(L) - 1)
    e = min(1.0, (0.955 * W - g * (len(L) - 1)) / (lp - g * (len(L) - 1)))
    o = np.zeros((h, W, 3), np.uint8)
    m = np.zeros((h, W), np.float32)
    x = (W - (sum(q[1] for q in L) * h * e + g * (len(L) - 1))) / 2
    for n, ap, c in L:
        w = int(ap * h * e)
        a = photo(n, 1600)
        i = int(x)
        o[:, i : i + w] = slow_push.reduce_and_extract(a, clip_view.free_window(a, w / h, c, 1.0), w, h)
        m[:, i : i + w] = 1
        x += w + g
    return o, m


class WaterMirror:
    """A water line divides the frame: one row of photos above, the other story as a reflection below (right way up, rippled).

    Every `pas` seconds, the water turns over: the two rows tip around the horizon and swap places. rangs = [(photos, date)]
    in the order in which they pass on top (the stories alternate); vers = view that opens from the horizon at the end,
    during `suite` seconds; bas = scale of the reflection. A theme gives `ground(W, H, x, seed)` (the night behind) and
    `word(text, px)` (mask of the date), and may change `light`.
    """

    lead = 0.25
    light = np.array((255, 248, 236), np.float32)  # of the date (BGR)

    def __init__(s, rangs, pas=2.4, vers=None, suite=3.0, bas=0.5):
        s.R, s.pas, s.v, s.su, s.ba = rangs, pas, vers, suite, bas
        s.n = rangs[0][0][0] if isinstance(rangs[0][0][0], str) else rangs[0][0][0][0]
        s.duree = pas * len(rangs) + suite
        s.c = {}

    def ground(s, W, H, x, seed):
        raise NotImplementedError

    def word(s, text, px):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def rang(s, k, W, h):
        """row k at width W and height h (kept on the instance)"""
        if (k, W, h) not in s.c:
            s.c[(k, W, h)] = s.row(s.R[k][0], W, h)
        return s.c[(k, W, h)]

    def row(s, ns, W, h):
        return photo_row(ns, W, h)

    def _pose(s, o, k, W, H, y0, h, an, sens, al=1.0, onde=None, ech=1.0):
        """row k hung on the line y0; an = tilt (0 = upright, pi/2 = flat towards us); sens = -1 above, +1 below"""
        c = math.cos(an)
        if c < 0.02 or al <= 0 or k >= len(s.R):
            return
        a, m = s.rang(k, W, h)
        D_ = 2.4 * H
        b = h * ech
        f = D_ / (D_ - b * math.sin(an))
        g = 0.012 * H
        yp, yl = y0 + sens * g, y0 + sens * (g + b * c * f)
        X = lambda x, e: W / 2 + (x - W / 2) * ech * e  # noqa: E731
        haut = [(X(0, f), yl), (X(W, f), yl)] if sens < 0 else [(X(0, 1), yp), (X(W, 1), yp)]
        basq = [(X(W, 1), yp), (X(0, 1), yp)] if sens < 0 else [(X(W, f), yl), (X(0, f), yl)]
        M = cv2.getPerspectiveTransform(np.float32([(0, 0), (W, 0), (W, h), (0, h)]), np.float32(haut + basq))
        q = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA if ech < 1 else cv2.INTER_LINEAR)
        mm = cv2.warpPerspective(m, M, (W, H), flags=cv2.INTER_LINEAR)
        if onde is not None:
            q = cv2.remap(q, *onde, cv2.INTER_LINEAR)
            mm = cv2.remap(mm, *onde, cv2.INTER_LINEAR)
        hl = cv2.GaussianBlur(cv2.resize(mm, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 0.007 * H)
        hl = cv2.resize(hl, (W, H))
        z = slice(0, int(y0)) if sens < 0 else slice(int(y0), H)
        o[z] += (hl[z] * (1 - mm[z]) * 0.34 * al)[..., None] * np.float32([255, 160, 70])
        w = (mm[z] * al)[..., None]
        q = q[z].astype(np.float32) * (1.0 - 0.30 * math.sin(an))
        if sens > 0:
            v = np.linspace(0, 1, H - int(y0), dtype=np.float32)[:, None, None]
            q = q * (0.90 - 0.42 * v) + np.float32([70, 30, 8]) * (0.10 + 0.34 * v)
        o[z] = o[z] * (1 - w) + q * w

    def image(s, t, d, W, H, dessous=None):
        u = max(0.0, t - s.lead)
        N = len(s.R)
        k = min(N - 1, int(u / s.pas))
        x = u - k * s.pas
        y0 = 0.645 * H
        hh = int(0.605 * H)
        FL = 0.56
        o = s.ground(W, H, 0.025 * u, 3).astype(np.float32)
        v = np.linspace(0, 1, H - int(y0), dtype=np.float32)[:, None, None]
        o[int(y0) :] = o[int(y0) :] * 0.35 + np.float32([92, 44, 12]) * (1 - v) + np.float32([30, 11, 3]) * v
        dern = k == N - 1
        fin = smootherstep((u - (N * s.pas - 0.75)) / 0.75) if s.v else 0.0
        a = 0.0 if dern else min(1.0, max(0.0, (x - s.pas + FL) / FL))
        e = smootherstep(a) * math.pi
        mo = 1 + 1.6 * math.sin(e) + 1.2 * math.exp(-x * 3) * (k > 0)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        p = np.clip((yy - y0) / (H - y0), 0, 1)
        on = (xx + 0.0032 * W * mo * p * np.sin(2 * math.pi * (9 * p**0.7) - 3.2 * u) * (0.4 + p), yy + 0.0016 * H * mo * np.sin(xx / W * 21 + 2.1 * u) * p)
        if e <= math.pi / 2:
            an = min(e, math.pi / 2)
            ar = smootherstep((x - 0.22) / 0.5) if k else 1.0  # after the flip, the reflection gives way to the next photo
            if dern:
                s._pose(o, k - 1, W, H, y0, hh, fin * math.pi / 2, 1, 1.0, on, s.ba)  # at the end the two stories fold together into the horizon
            elif k and ar < 1:
                s._pose(o, k - 1, W, H, y0, hh, an, 1, 1 - ar, on, s.ba)
            s._pose(o, k + 1, W, H, y0, hh, an, 1, ar * (1 - fin), on, s.ba)
            s._pose(o, k, W, H, y0, hh, an if not fin else fin * math.pi / 2, -1)
        else:
            an = math.pi - e
            s._pose(o, k, W, H, y0, hh, an, 1, 1.0, on, s.ba)
            s._pose(o, k + 1, W, H, y0, hh, an, -1)
        li = np.exp(-(((np.arange(H, dtype=np.float32) - y0) / (0.0045 * H)) ** 2))[:, None, None] * (0.42 + 0.5 * math.sin(min(e, math.pi)) + 0.5 * fin)
        bx = (0.45 + 0.55 * np.sin(np.arange(W, dtype=np.float32) / W * math.pi))[None, :, None]
        o += li * bx * np.float32([255, 214, 160])
        o = np.clip(o, 0, 255).astype(np.uint8)
        j = k + (e > math.pi / 2)
        m = s.word(s.R[j][1], round(0.050 * H))
        g = 1 - abs(math.sin(e)) if not dern else 1 - fin
        additive.add_light(o, int(0.022 * W), int(y0 + 0.022 * H), m.astype(np.float32) / 255 * g * min(1.0, u / 0.4), s.light)
        T0 = N * s.pas - 0.45
        if s.v and u > T0:  # the horizon opens onto the shared image
            q = s.v.image(u - T0 + s.lead, s.su + 0.5, W, H)
            ou = smootherstep((u - T0) / 0.9) * max(y0, H - y0) * 1.15
            z = np.clip((ou - np.abs(yy[:, :1] - y0)) / (0.05 * H) + 0.0, 0, 1)[..., None]
            o = np.clip(o * (1 - z) + q * z, 0, 255).astype(np.uint8)
        return o
