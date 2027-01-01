"""A series of photos held on one common point: the point does not move on screen, the rest of the world changes around it.

    AnchoredSeries([(name, x, y, size), …], …)    the view

The same summit under five lights, the same sun over three beaches, a rider who comes closer from photo to photo: each
photo gives the place of the common subject (x, y, fractions of the photo) and its size (fraction of the height of the
photo). One single camera move carries the whole series: the subject keeps its place and its size on screen while
the photos follow one another, and no photo ever shows its edge.
"""

import math

import cv2
import numpy as np

from atelier.compose.easing import step_between
from atelier.core import photos
from atelier.core.engine import FPS
from atelier.wipes.openings import light_spread


class AnchoredSeries:
    """photos_ = [(name, x, y, size)]: the common point and the size of the subject in each photo.

    passing    seconds of each passage from one photo to the next
    zoom       drift of the camera over the whole shot (1.10 = it advances by 10 %)
    mode       "halo": the next photo opens from the point, like a light; "crossfade"
    weights    share of the time given to each photo (default: equal)
    target     (X, Y), fractions of the frame: imposes the place of the point on screen
    approach   the subject grows steadily from the first photo to the last (someone coming closer)
    rise       one single long move forward instead of a move per photo: the tightest rising curve above the framing each photo needs
    """

    read_factor, read_max = 1.35, 5184  # a photo is read at this many times the width of the frame, never beyond this width

    def __init__(s, photos_, passing=0.7, zoom=1.08, mode="halo", weights=None, target=None, approach=False, rise=False):
        s.p, s.passing, s.zoom, s.mode, s.weights, s.target, s.approach, s.rise = (
            photos_,
            passing,
            zoom,
            mode,
            weights or [1.0] * len(photos_),
            target,
            approach,
            rise,
        )
        s._c = {}

    def base(s, W, H):
        return None

    def read(s, i, W):
        return photos.photo(s.p[i][0], min(s.read_max, int(W * s.read_factor)))

    def plan(s, d, W, H):
        """The move of the whole shot, frame by frame: -> (presence of each photo, X, Y of the point, log of the size of the subject, sizes of the photos)."""
        S = step_between
        k = (round(d, 3), W)
        if k in s._c:
            return s._c[k]
        n = len(s.p)
        N = int(d * FPS) + 3
        t = np.arange(N) / FPS
        w = np.array(s.weights, float)
        b = np.r_[0, np.cumsum(w / w.sum())] * d
        dim = []
        pose = []
        for i, (name, ax, ay, ta) in enumerate(s.p):
            a = s.read(i, W)
            h_, w_ = a.shape[:2]
            dim.append((w_, h_))
            sc = max(W / w_, H / h_) * 1.004
            if s.target:
                X, Y = s.target[0] * W, s.target[1] * H
                sc = max(sc, X / (ax * w_), (W - X) / ((1 - ax) * w_), Y / (ay * h_), (H - Y) / ((1 - ay) * h_)) * 1.002
            else:
                X = W / 2 + (ax - 0.5) * w_ * sc
                ty = ay * h_ * sc
                lo, hi = H - (1 - ay) * h_ * sc, ty
                Y = np.clip(H * 0.5 + (ay - 0.5) * H, lo, hi)
            pose.append((X, Y, math.log(sc * ta * h_)))
        P = np.array(pose)
        e = np.zeros((n, N))
        X, Y, L = np.zeros(N), np.zeros(N), np.zeros(N)
        for i in range(n):
            e[i] = 1.0 if i == 0 else S(t, b[i] - s.passing / 2, b[i] + s.passing / 2)
        wide = max(s.passing, 0.35 * d / n)
        for j, O in enumerate((X, Y, L)):
            O += P[0, j]
            for i in range(1, n):
                O += (P[i, j] - P[i - 1, j]) * S(t, b[i] - wide * 0.8, b[i] + wide * 0.8)
        if s.approach:  # a steady approach: the size of the subject grows regularly
            L = np.interp(t, (b[:-1] + b[1:]) / 2, P[:, 2] + 0.5 * np.gradient(P[:, 2]))
            L = cv2.GaussianBlur(L.astype(np.float32)[None], (0, 0), max(1, 0.25 * FPS), borderType=cv2.BORDER_REPLICATE)[0]
        L = L + math.log(s.zoom) * t / d
        need = np.full(N, -9.0)
        for i, (name, ax, ay, ta) in enumerate(s.p):
            w_, h_ = dim[i]
            seen = (e[i] > 0) & ((e[i + 1] < 1) if i + 1 < n else True)
            sc = np.maximum.reduce([X / (ax * w_), (W - X) / ((1 - ax) * w_), Y / (ay * h_), (H - Y) / ((1 - ay) * h_)])
            need = np.where(seen, np.maximum(need, np.log(np.maximum(sc, 1e-6) * ta * h_)), need)
        if s.rise:  # one long move forward: the tightest rising curve above the framing needed
            i0 = int(min(1.2, d * 0.1) * FPS)
            pts = [(i0, float(need[0]))] + [(j, float(need[j])) for j in range(i0 + 1, N)]
            env = []
            for p_ in pts:
                while len(env) > 1 and (env[-1][1] - env[-2][1]) * (p_[0] - env[-1][0]) <= (p_[1] - env[-1][1]) * (env[-1][0] - env[-2][0]):
                    env.pop()
                env.append(p_)
            env = [q_ for j, q_ in enumerate(env) if j == 0 or q_[1] > env[j - 1][1] + 1e-6]
            m = np.interp(np.arange(N), [q_[0] for q_ in env], [q_[1] for q_ in env])
            m = np.maximum.accumulate(m) + math.log(s.zoom) * t / d + 0.006
            g_ = int(1.0 * FPS)
            m = np.r_[np.full(3 * g_, m[0]), m, m[-1] + (np.arange(1, 3 * g_ + 1)) * (m[-1] - m[-2])]
            m = cv2.GaussianBlur(m.astype(np.float32)[None], (0, 0), g_ * 0.7)[0][3 * g_ : -3 * g_]
            s._c[k] = (e, X, Y, np.maximum(m, need) + 0.002, dim)
            return s._c[k]
        m = np.maximum(L, need)
        r = int(0.4 * FPS)
        m = cv2.dilate(m.astype(np.float32)[None], np.ones((1, 2 * r + 1)))[0]
        m = cv2.GaussianBlur(m[None], (0, 0), r / 2.2, borderType=cv2.BORDER_REPLICATE)[0]
        q = np.maximum(m, need) + 0.002
        s._c[k] = (e, X, Y, q, dim)
        return s._c[k]

    def image(s, t, d, W, H, under=None):
        e, X, Y, L, dim = s.plan(d, W, H)
        f = min(len(X) - 1.001, max(0.0, t * FPS))
        j = int(f)
        g = f - j

        def at(q):
            return q[j] * (1 - g) + q[j + 1] * g

        x, y, l = at(X), at(Y), math.exp(at(L))
        o = None
        for i, (name, ax, ay, ta) in enumerate(s.p):
            k = at(e[i])
            ks = at(e[i + 1]) if i + 1 < len(s.p) else 0.0
            if k <= 0 or ks >= 1:
                continue
            w_, h_ = dim[i]
            sc = l / (ta * h_)
            a = s.read(i, W)
            M = np.float32([[sc, 0, x - ax * w_ * sc], [0, sc, y - ay * h_ * sc]])
            im = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if sc < 0.6 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if o is None:
                o = im
                continue
            if s.mode == "halo":
                o = light_spread(o, im, k, x / W, y / H)
            else:
                o = cv2.addWeighted(o, 1 - k, im, k, 0)
        return o
