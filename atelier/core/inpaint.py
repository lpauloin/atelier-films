"""Erase a subject by copying real pieces of the surrounding scenery.

    inpaint(image, hole, graine=1) -> image

`hole` is a mask (255 = to be filled). Similar patches are searched from coarse to fine: nothing is invented,
everything comes from the photo. `layers.prepare` uses it for the background behind a cut-out subject.

`remplir` is the former French name of `inpaint`; `graine` is the random seed.
"""

import cv2, numpy as np


def _level(a, T, off, it, g, R=3):
    """a: float image (h,w,3) with a first guess inside the hole T; off: offsets (h,w,2); returns a and off, improved"""
    h, w = T.shape
    K = 2 * R + 1
    src = cv2.erode((~T).astype(np.uint8), np.ones((K, K), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    src[:R] = src[-R:] = False
    src[:, :R] = src[:, -R:] = False
    sy, sx = np.where(src)
    if len(sy) < 50:
        return a, off
    zone = cv2.dilate(T.astype(np.uint8), np.ones((K, K), np.uint8)) > 0
    ty, tx = np.where(zone)
    n = len(ty)
    idx = -np.ones((h, w), np.int32)
    idx[ty, tx] = np.arange(n)
    oy, ox = off[ty, tx, 0], off[ty, tx, 1]
    y, x = ty + oy, tx + ox
    bad = (y < 0) | (y >= h) | (x < 0) | (x >= w)
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    bad |= ~src[y, x]
    k = g.integers(0, len(sy), n)
    y, x = np.where(bad, sy[k], y), np.where(bad, sx[k], x)
    d = [(i, j) for i in range(-R, R + 1) for j in range(-R, R + 1)]
    dy = np.array([q[0] for q in d])
    dx = np.array([q[1] for q in d])

    def cost(yy, xx, P):
        return ((a[(yy[:, None] + dy), (xx[:, None] + dx)] - P) ** 2).sum((1, 2)) + ((yy - ty) * 60.0 / h) ** 2 * K + ((xx - tx) * 14.0 / w) ** 2 * K

    for _ in range(it):
        P = a[np.clip(ty[:, None] + dy, 0, h - 1), np.clip(tx[:, None] + dx, 0, w - 1)]
        c = cost(y, x, P)

        def attempt(yy, xx):
            nonlocal y, x, c
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            yy, xx = np.where(ok, yy, y), np.where(ok, xx, x)
            ok &= src[yy, xx]
            yy, xx = np.where(ok, yy, y), np.where(ok, xx, x)
            e = cost(yy, xx, P)
            m = e < c
            y, x, c = np.where(m, yy, y), np.where(m, xx, x), np.where(m, e, c)

        for s in (8, 4, 2, 1, 1):
            for v, u in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                q = idx[np.clip(ty + v * s, 0, h - 1), np.clip(tx + u * s, 0, w - 1)]
                ok = q >= 0
                attempt(np.where(ok, y[q] - v * s, y), np.where(ok, x[q] - u * s, x))
        r = max(h, w) // 2
        while r >= 1:
            attempt(y + g.integers(-r, r + 1, n), x + g.integers(-r, r + 1, n))
            r //= 2
        so = np.zeros((h * w, 3), np.float64)
        po = np.zeros(h * w)
        p = 1 / (1 + c / (np.median(c) + 1e-3))  # vote of the overlapping patches
        for v, u in d:
            Y, X = ty + v, tx + u
            ok = (Y >= 0) & (Y < h) & (X >= 0) & (X < w)
            i = (Y * w + X)[ok]
            val = a[(y + v)[ok], (x + u)[ok]]
            q = p[ok] * np.exp(-(v * v + u * u) / 6.0)
            for k in range(3):
                so[:, k] += np.bincount(i, val[:, k] * q, h * w)
            po += np.bincount(i, q, h * w)
        e = (so / np.maximum(po, 1e-9)[:, None]).reshape(h, w, 3)
        a = np.where(T[..., None], e, a).astype(np.float32)
    o = np.zeros((h, w, 2), np.int32)
    o[ty, tx, 0], o[ty, tx, 1] = y - ty, x - tx
    return a, o


def inpaint(img, T, graine=1):
    """Fill the hole T (boolean, H x W) of img (uint8, H x W x 3) with patches taken from the rest of img; graine = random seed."""
    H, W = T.shape
    g = np.random.default_rng(graine)
    q = 8
    sizes = [(H // (q * f), W // (q * f)) for f in (4, 2, 1)]
    off = None
    for i, (h, w) in enumerate(sizes):
        p = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        t = cv2.resize(T.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 4
        if off is None:
            a = cv2.inpaint(p, t.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
            off = np.full((h, w, 2), 10**6, np.int32)
        else:
            up = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
            a = np.where(t[..., None], up, p).astype(np.float32)
            off = 2 * cv2.resize(off.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        a, off = _level(a, t, off, (8, 5, 3)[i], g)
    h, w = t.shape
    ys, xs = np.where(T)
    fy, fx = (ys + 0.5) * h / H - 0.5, (xs + 0.5) * w / W - 0.5
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    s = np.zeros((len(ys), 3), np.float32)
    pp = np.zeros(len(ys), np.float32)
    for v in (0, 1):  # seam: the 4 neighbouring patches are blended, at full resolution
        for u in (0, 1):
            Y, X = np.clip(y0 + v, 0, h - 1), np.clip(x0 + u, 0, w - 1)
            o = off[Y, X]
            yy, xx = np.clip(ys + o[:, 0] * H // h, 0, H - 1), np.clip(xs + o[:, 1] * W // w, 0, W - 1)
            p = np.maximum(0, 1 - np.abs(fy - y0 - v)) * np.maximum(0, 1 - np.abs(fx - x0 - u))
            p = (p**2 * t[Y, X] * ~T[yy, xx]).astype(np.float32) + 1e-6
            s += img[yy, xx] * p[:, None]
            pp += p
    o = img.copy()
    o[ys, xs] = (s / pp[:, None]).astype(np.uint8)
    return o


remplir = inpaint
