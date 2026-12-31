"""A fixed set and groups of people placed on it like figurines: each group hops in as if moved by hand, settles, changes pose, leaves."""

import functools
import math

import cv2
import numpy as np

from atelier.core.photos import paste


class FixedSet:
    """Registered photos of one same set, given as three callables: photos_(n) -> image, masks(n) -> silhouettes, empty() -> the empty set.

    bande = (top, bottom) rows kept; the picture is scaled to the height of the frame and the sides are completed by two
    uprights, which a theme draws in `sides(W, H, w)` -> (left, right) images H high and at least (W - w) // 2 wide.
    """

    def __init__(s, photos_, masks, empty, band, colour=None):
        s.p, s.m, s.v, s.b, s.c = photos_, masks, empty, band, colour

    def sides(s, W, H, w):
        raise NotImplementedError

    @functools.lru_cache(4)
    def _geo(s, W, H):
        h = s.b[1] - s.b[0]
        k = H / h
        return k

    def frame(s, a, W, H):
        k = H / (s.b[1] - s.b[0])
        w = min(W, round(a.shape[1] * k))
        i = cv2.resize(a[s.b[0] : s.b[1]], (w, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if a.ndim == 2:
            o = np.zeros((H, W), a.dtype)
            o[:, (W - w) // 2 : (W - w) // 2 + w] = i
            return o
        g, d = s.sides(W, H, w)
        o = np.zeros((H, W, 3), np.uint8)
        m = (W - w) // 2
        o[:, m : m + w] = i
        o[:, :m] = g[:, :m]
        o[:, m + w :] = cv2.resize(d, (W - m - w, H)) if W - m - w != d.shape[1] else d
        return o

    @functools.lru_cache(12)
    def photo(s, n, W, H):
        return s.frame(s.p(n), W, H)

    @functools.lru_cache(12)
    def mask(s, n, W, H):
        return s.frame(s.m(n), W, H)

    @functools.lru_cache(2)
    def empty(s, W, H):
        return s.frame(s.v(), W, H)


class HoppingGroups:
    """groups = [(n1, n2…)]; each group arrives in small hops, as if moved by hand, settles (real photo), changes pose, leaves while the next one arrives.

    decor = a FixedSet; step = how long a pose is held, va = duration of an arrival; a group can also be ((n1, n2…), step, va)
    to vary the tempo; the first group is already in place; hops = hops per arrival.
    """

    def __init__(s, decor, groups, step=0.8, va=0.95, hops=3):
        s.de, s.g, s.step, s.va, s.bo = decor, groups, step, va, hops
        s.form = "arche"
        s.pp = [g[1] if isinstance(g[0], tuple) else step for g in s.g]
        s.vv = [g[2] if isinstance(g[0], tuple) else va for g in s.g]
        s.g = [g[0] if isinstance(g[0], tuple) else g for g in s.g]

    def duration(s):
        return sum(len(g) * p for g, p in zip(s.g, s.pp)) + sum(s.vv[1:])

    def _hop(s, x):
        f = x * s.bo
        i = math.floor(f)
        q = f - i
        e = q * q * (3 - 2 * q)
        return (i + e) / s.bo, 4 * q * (1 - q)

    def _lay(s, o, n, x, y, r, W, H):
        a, m = s.de.photo(n, W, H), s.de.mask(n, W, H)
        M = cv2.getRotationMatrix2D((W * 0.6, H * 0.95), r, 1.0)
        M[:, 2] += (x, y)
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        om = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4)), (0, 0), W / 260)
        om = cv2.resize(cv2.warpAffine(om, np.float32([[1, 0, W / 700], [0, 1, H / 300]]), (W // 4, H // 4)), (W, H))
        o = (o * (1 - om[..., None] / 255.0 * 0.28)).astype(np.uint8)
        return paste(o, a, m, 0, 0)

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        for i, g in enumerate(s.g):
            step = s.pp[i]
            L = len(g) * step
            va = s.vv[min(i + 1, len(s.g) - 1)]
            if t < L or i == len(s.g) - 1:
                j = min(int(t / step), len(g) - 1)
                a = s.de.photo(g[j], W, H)
                q = (t - j * step) / 0.16
                return a if j == 0 or q >= 1 else cv2.addWeighted(s.de.photo(g[j - 1], W, H), 1 - q, a, q, 0)
            t -= L
            if t < va:
                o = s.de.empty(W, H).copy()
                x = t / va
                f = min(1, t / 0.10, (va - t) / 0.10)
                u, h = s._hop(min(1.0, x / 0.82))
                sg = -1 if i % 2 else 1
                n0, n1 = g[-1], s.g[i + 1][0]
                px = (u**1.35) * W * 0.95 * -sg
                o1 = s._lay(o, n0, px, -h * H * 0.035, 1.6 * h * sg, W, H)
                u, h = s._hop(max(0.0, (x - 0.18) / 0.82))
                o1 = s._lay(o1, n1, (1 - u) ** 1.35 * W * 0.95 * sg, -h * H * 0.035, 1.6 * h * sg, W, H)
                if f < 1:
                    b = s.de.photo(n0 if x < 0.5 else n1, W, H)
                    o1 = cv2.addWeighted(b, 1 - f, o1, f, 0)
                return o1
            t -= va

    def base(s, W, H):
        return None
