"""The pull-back of a photo mosaic: we leave one full-frame photo, pull back, and it was only one tile among a thousand that draw another photo."""

import functools
import os

import cv2
import numpy as np

from atelier.core.engine import D, smooth
from atelier.core.photos import framing, photo
from atelier.views import clip_view, slow_push


def reduced_centre(a, f, W, H):
    """The image a reduced by f, cropped to its central W x H (never smaller than the frame)."""
    w, h = round(a.shape[1] * f), round(a.shape[0] * f)
    q = cv2.resize(a, (max(W, w), max(H, h)), interpolation=cv2.INTER_AREA)
    y, x = (q.shape[0] - H) // 2, (q.shape[1] - W) // 2
    return q[y : y + H, x : x + W]


@functools.lru_cache(4000)
def small(n, folder):
    """Photo n small: the file <folder>/<n>.jpg when it exists (thumbnails made beforehand), else the photo read at 400 pixels."""
    f = f"{folder}/{n}.jpg"
    a = cv2.imread(f) if os.path.exists(f) else None
    return a if a is not None else photo(n, 400)


@functools.lru_cache(6000)
def thumbnail(n, w, folder):
    """Photo n as a 16:9 tile w pixels wide, cropped on its subject; small tiles come from `small(n, folder)`."""
    h = w * 9 // 16
    if w > 260:
        return slow_push.cut(n, w, h)
    a = small(n, folder)
    r = a.shape[1] / a.shape[0]
    cx, cy = framing(n, r)[:2]
    q = min(1.0, 16 / 9 / r), min(1.0, r * 9 / 16)
    x, y = min(max(cx - q[0] / 2, 0), 1 - q[0]), min(max(cy - q[1] / 2, 0), 1 - q[1])
    a = a[round(y * a.shape[0]) : round((y + q[1]) * a.shape[0]), round(x * a.shape[1]) : round((x + q[0]) * a.shape[1])]
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)


class PhotoMosaic:
    """departure = full-frame view at the start (the shot begins exactly on it); target = view of the photo formed by all the others.

    nearby = photos chosen around the starting one; names = pool of photos; n = tiles per side; pullback = seconds of the
    pull-back; waiting = seconds before it starts; sharp = seconds the target takes to come out sharp at the end. Both views
    are objects with `bare(u, W, H)` and `n`. A theme gives `thumb(n, w)`, the tile of a photo (see `thumbnail`).
    The sheets of tiles are kept as PNG files in <film>/<cache>.
    """

    cache = "work/bl"

    def __init__(s, departure, target, nearby, names, n=45, pullback=7.5, waiting=0.6, sharp=1.6):
        s.a, s.b, s.p, s.all_names, s.k, s.r, s.w, s.sharp = departure, target, nearby, names, n, pullback, waiting, sharp
        s.form = "mosaic"

    def thumb(s, n, w):
        return thumbnail(n, w, D + "/work/thumbnails")

    def base(s, W, H):
        return None

    @functools.lru_cache(1)
    def plan(s):
        """choice of the photos: closest average colour, with no identical neighbours"""
        k = s.k
        c = cv2.cvtColor(cv2.resize(s.b.bare(0, 1280, 720), (k, k), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        M = np.array([cv2.cvtColor(np.float32(s.thumb(n, 64).reshape(-1, 3).mean(0) / 255).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0] for n in s.all_names])
        G = {}
        us = np.zeros(len(s.all_names))
        m = k // 2
        R = [(j, i) for j in range(k) for i in range(k)]
        R.sort(key=lambda p: max(abs(p[0] - m), abs(p[1] - m)))
        for q, (j, i) in enumerate(R):
            if q == 0:
                G[j, i] = s.a.n
                continue
            if q <= len(s.p):
                G[j, i] = s.p[q - 1]
                continue
            v = np.linalg.norm((M - c[j, i]) * (1, 0.7, 0.7), axis=1) + us * 1.6
            for o in np.argsort(v)[:60]:
                if all(G.get((j + a, i + b)) != s.all_names[o] for a in range(-3, 4) for b in range(-3, 4)):
                    break
            G[j, i] = s.all_names[o]
            us[o] += 1
        return G

    @functools.lru_cache(3)
    def sheet(s, side, tw):
        """the side x side central bricks, each tw pixels wide"""
        f = f"{D}/{s.cache}/sheet_{side}_{tw}_{s.k}_{clip_view.crc(s.a.n + s.b.n + ''.join(s.p))}.png"
        if os.path.exists(f):
            return cv2.imread(f)
        th = tw * 9 // 16
        o = np.zeros((side * th, side * tw, 3), np.uint8)
        G = s.plan()
        m = s.k // 2
        h = side // 2
        b = max(1, tw // 64)
        for y in range(side):
            for x in range(side):
                n = G[m - h + y, m - h + x]
                v = (s.a.bare(0, tw, th) if (y, x) == (h, h) else s.thumb(n, tw)).copy()
                if (y, x) != (h, h):
                    v[:b] = np.minimum(v[:b] * 1.25 + 14, 255)
                    v[-b:] = v[-b:] * 0.6
                    v[:, -b:] = v[:, -b:] * 0.7
                o[y * th : (y + 1) * th, x * tw : (x + 1) * tw] = v
        os.makedirs(os.path.dirname(f), exist_ok=True)  # the folder may not exist yet
        q = f[:-4] + f"_{os.getpid()}.png"
        cv2.imwrite(q, o)
        os.replace(q, f)
        return o

    def image(s, t, d, W, H, under=None):
        t0 = max(0.0, t - 0.25)
        u = min(1.0, max(0.0, (t0 - s.w) / s.r))
        e = 0.55 * u * u * (3 - 2 * u) + 0.45 * smooth(u)
        z = s.k ** (1 - e)
        T = W * z / s.k
        if u <= 0:
            return s.a.bare(0, W, H)
        L = [(5, W), (15, round(W / 3.75) // 16 * 16), (s.k, max(32, round(W / 20) // 16 * 16))]
        L = [(c, tw) for i, (c, tw) in enumerate((min(c, s.k), tw) for c, tw in L) if c not in [min(x[0], s.k) for x in L[:i]]]
        o = None  # a sheet never holds more bricks per side than the mosaic: with n < 15 the middle sheet is the whole mosaic
        for c, tw in L:
            if c * T >= W * 0.999 and c * T * 9 / 16 >= H * 0.999 * 1.0:
                a = s.sheet(c, tw)
                f = T / tw
                o = (
                    cv2.warpAffine(
                        a,
                        np.float32([[f, 0, W / 2 - f * a.shape[1] / 2 + (f - 1) / 2], [0, f, H / 2 - f * a.shape[0] / 2 + (f - 1) / 2]]),
                        (W, H),
                        flags=cv2.INTER_AREA if f > 0.5 else cv2.INTER_AREA,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    if f > 0.55
                    else reduced_centre(a, f, W, H)
                )
                break
        v = smooth((u - 0.45) / 0.55) * 0.60
        q = max(0.0, min(1.0, (t0 - s.w - s.r - 0.2) / s.sharp))
        q = smooth(q)
        v = v + (1 - v) * q
        if v > 0:
            g = s.b.bare(max(0.0, (t0 - s.w - s.r) / max(0.1, d - 0.5 - s.w - s.r)) * 1.0, W, H)
            g2 = cv2.warpAffine(g, np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]]), (W, H)) if z > 1.0005 else g
            o = cv2.addWeighted(o, 1 - v, g2, v, 0)
        return o
