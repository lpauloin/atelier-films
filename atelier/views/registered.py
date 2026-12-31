"""Views made of several photos of one scene registered on each other: what they share stays still to the pixel, the rest changes on the beats.

    LivingPhoto     the poses of one scene shown in turn: the background does not move, the people do
    CastPanels      one panel per person, each head taken from the registered poses of a group photo
    TwoPointLock    photos taken from slightly different spots, locked on two common points
    PinnedFrame     a cardboard frame held by everyone in turn, pinned in place while the faces change inside it

The registered files are computed once and kept by the look (`staging.Staging.aligned`, `cache_path`).
"""

import functools
import os

import cv2
import numpy as np

from atelier.compose import array_cache, easing
from atelier.core.photos import paste
from atelier.views import burst, shaken, staging


class LivingPhoto(staging.Staging):
    """living photo: `ns` registered poses, `pattern` = pose to show at each step of `per` beats (back and forth by default). The background stays still."""

    def __init__(s, ns, step, pattern=None, per=1, z=(1.0, 1.05), anchor=None, whole=False, **k):
        s.ns, s.step, s.per, s.z, s.anchor, s.whole, s.k = list(ns), step, per, z, anchor, whole, k
        s.pattern = list(pattern) if pattern else burst.back_and_forth(len(s.ns))

    def pose(s, t):
        return burst.pose_on_beat(t, s.step, s.per, s.pattern, s.lead)

    def image(s, t, d, W, H, under=None):
        F = s.aligned(s.ns, max(1920, s.read_width(W)), **s.k)
        a = staging.load(F[s.pose(t)])
        u = min(1.0, t / max(d, 0.1))
        z = s.z[0] + (s.z[1] - s.z[0]) * u
        if s.whole:
            o = s.backdrop(W, H, t)
            hp = int(0.92 * H)
            q = cv2.resize(a, (round(a.shape[1] * hp / a.shape[0]), hp), interpolation=cv2.INTER_AREA)
            b = int(0.016 * H)
            return s.lay(o, cv2.copyMakeBorder(q, b, b, b, b, cv2.BORDER_CONSTANT, value=s.paper), W / 2, H / 2, 0)
        cx, cy, zm = s.framing(s.ns[0], a.shape[1], a.shape[0], W, H, s.anchor)
        return s.show(a, W, H, cx, cy, max(1.0, min(z, zm)), s.ns[0])


class CastPanels(staging.Staging):
    """the cast in order of appearance: portraits taken from the registered poses of a group photo, one painted panel per person, one per beat, and each person moves from one pose to the next. heads (heads) = [(cx, cy, frame height)] as fractions of the photo"""

    def __init__(
        s,
        ns,
        heads,
        step,
        L=4800,
        tones=(staging.RED, staging.TURQUOISE, staging.YELLOW, staging.ORANGE, staging.GREEN),
        shift=0,
        height=0.70,
        per=1,
        every=1.0,
    ):
        s.ns, s.te, s.step, s.L, s.tones, s.offset, s.ha, s.per, s.every = list(ns), heads, step, L, tones, shift, height, per, every

    def image(s, t, d, W, H, under=None):
        F = s.aligned(s.ns, s.L, threshold=16)
        b = s.beat(t)
        n = len(s.te)
        o = np.zeros((H, W, 3), np.uint8)
        w = W / n
        for i, (cx, cy, hh) in enumerate(s.te):
            x0, x1 = int(round(i * w)), int(round((i + 1) * w))
            fo = s.flat(x1 - x0, H, s.tones[(i + s.offset) % len(s.tones)], 20 + i)
            e = 1 if i == 0 and b < 0 else easing.damped_bounce((b - i * s.every) * s.step * 1.5 + 0.12, 1.5, 6)
            y = 0 if i % 2 else 1
            o[:, x0:x1] = fo if b >= i * s.every - 0.25 else s.flat(W, H, s.night, 30)[:, x0:x1]
            if b < i * s.every - 0.25:
                continue
            f = F[[0, 1, 2, 3, 2, 1][int(max(0, b + i * 2)) // s.per % 6] % len(F)]
            k = head_crop(f, cx, cy, hh, int((x1 - x0) * 0.90), int(H * s.ha))
            mb = max(3, int(0.008 * H))
            k = cv2.copyMakeBorder(k, mb, mb, mb, mb, cv2.BORDER_CONSTANT, value=s.paper)
            Y = int(H * 0.5 - k.shape[0] / 2 + (1 - e) * H * (1 if y else -1))
            X = (x0 + x1 - k.shape[1]) // 2
            paste(o, np.zeros_like(k), np.full(k.shape[:2], 90, np.uint8), X + 6, Y + 9)
            paste(o, k, np.full(k.shape[:2], 255, np.uint8), X, Y)
        return o


@functools.lru_cache(140)
def head_crop(f, cx, cy, hh, w, h):
    """the image file f cropped around a head: (cx, cy) = its centre, hh = height of the crop, as fractions; -> w x h pixels, the head a little above the middle"""
    a = staging.load(f)
    H, W = a.shape[:2]
    ch = hh * H
    cw = ch * w / h
    x, y = int(np.clip(cx * W - cw / 2, 0, W - cw)), int(np.clip(cy * H - ch * 0.38, 0, H - ch))
    return cv2.resize(a[y : y + int(ch), x : x + int(cw)], (w, h), interpolation=cv2.INTER_AREA)


class TwoPointLock(staging.Staging):
    """photos taken from slightly different spots, locked on two common points (head and feet, the two ends of a beam…): the subject no longer moves, the rest changes on each beat. pts = [((xa, ya), (xb, yb))] as fractions; cadre = (cx, cy, width) in the first photo; ratio = width / height of the image shown"""

    def __init__(
        s,
        ns,
        pts,
        step,
        per=1,
        ratio=0.75,
        frame=(0.5, 0.5, 0.9),
        pattern=None,
        strokes=False,
        tones=(staging.RED, staging.YELLOW, staging.TURQUOISE, staging.CREAM, staging.ORANGE),
        seed=2,
    ):
        s.ns, s.p, s.step, s.per, s.ra, s.ca, s.ga, s.co, s.tones, s.seed = (
            list(ns),
            pts,
            step,
            per,
            ratio,
            frame,
            pattern or list(range(len(ns))),
            strokes,
            tones,
            seed,
        )

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        i = s.ga[int(max(0, (b + 0.02) // s.per)) % len(s.ga)]
        h = int(0.92 * H)
        w = int(h * s.ra)
        a = s.read(s.ns[i], 1700)
        A0 = s.read(s.ns[0], 1700).shape
        R = lambda p, q: np.array([p[0] * q[1], p[1] * q[0]])
        p, q = R(s.p[i][0], a.shape), R(s.p[i][1], a.shape)
        P, Q = R(s.p[0][0], A0), R(s.p[0][1], A0)
        z = complex(*(Q - P)) / complex(*(q - p))
        f = w / (s.ca[2] * A0[1])
        z *= f
        o0 = R(s.ca[:2], A0)
        c = np.array([w / 2, h / 2]) + (P - o0) * f
        M = np.float32([[z.real, -z.imag, 0], [z.imag, z.real, 0]])
        M[:, 2] = c - M[:, :2] @ p
        im = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_AREA if abs(z) < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        e = int(0.016 * H)
        im = cv2.copyMakeBorder(im, e, e, e, e, cv2.BORDER_CONSTANT, value=s.paper)
        o = s.backdrop(W, H, t, s.tones, seed=s.seed)
        s.lay(o, im, W / 2, H / 2, 0)
        return shaken.shake(o, (b % s.per) * s.step + 0.01, 0.02) if s.co and b >= 0 else o


class PinnedFrame(staging.Staging):
    """a cardboard frame through which everyone puts their head, from one photo to the next: the frame is pinned to the pixel, straightened until it fills a rectangle, and it is the friends who change inside it, on the beats. No cutout: the photo is shown, framed right on the edge of the cardboard.
    zones = polygons of the cardboard in each photo [(points, 255 or 0)] (registration uses it alone); corners = its four corners (top-left, top-right, bottom-right, bottom-left) in the ref photo; hole = the opening; fallback = order of the photos that complete the cardboard where one photo stops; sauf = {rank: polygons not to borrow (hands)}, filled by extending the cardboard"""

    def __init__(s, ns, step, zones, corners, hole, ref=0, per=2, pattern=None, height=0.94, seed=2, ratio=0.76, fallback=None, excluded=None):
        s.excluded = excluded or {}
        s.ns, s.step, s.z, s.c, s.t, s.ref, s.per, s.ga, s.ha, s.seed, s.ra, s.se = (
            list(ns),
            step,
            zones,
            corners,
            hole,
            ref,
            per,
            pattern or list(range(len(ns))),
            height,
            seed,
            ratio,
            fallback or list(range(len(ns))),
        )

    def prepare(s, h=1300):
        F = [s.cache_path(f"fitted_{array_cache.key(tuple(s.ns), s.z, s.c, s.t, s.ref, h, s.ra, s.se, s.excluded, 8)}_{i}.png") for i in range(len(s.ns))]
        if all(os.path.exists(f) for f in F):
            return F
        A = [s.read(n, 1800) for n in s.ns]
        w = int(h * s.ra)
        sf = cv2.SIFT_create(14000)
        Z = []
        R = A[s.ref]
        Q = cv2.getPerspectiveTransform(np.float32(np.array(s.c) * [R.shape[1], R.shape[0]]), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        for a, z in zip(A, s.z):
            m = np.zeros(a.shape[:2], np.uint8)
            [cv2.fillPoly(m, [np.int32(np.array(p) * [a.shape[1], a.shape[0]])], v) for p, v in z]
            Z.append(sf.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), m))
        X = []
        for i, a in enumerate(A):
            M = np.eye(3)
            if i != s.ref:
                m = [x for x, y in cv2.BFMatcher().knnMatch(Z[i][1], Z[s.ref][1], k=2) if x.distance < 0.78 * y.distance]
                p = np.float32([Z[i][0][x.queryIdx].pt for x in m])
                q = np.float32([Z[s.ref][0][x.trainIdx].pt for x in m])
                M, ok = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 4.0)
                ok = ok.ravel() > 0
                print(
                    "frame pinned",
                    s.ns[i],
                    int(ok.sum()),
                    "points",
                    round(float(np.hypot(*(cv2.perspectiveTransform(p[ok][:, None], M)[:, 0] - q[ok]).T).mean()), 2),
                    "px",
                    flush=True,
                )
            M = Q @ M
            X.append(
                (
                    cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT),
                    cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), M, (w, h)),
                    cv2.warpPerspective(
                        cv2.fillPoly(np.full(a.shape[:2], 255, np.uint8), [np.int32(np.array(z) * [a.shape[1], a.shape[0]]) for z in s.excluded.get(i, ())], 0)
                        if i in s.excluded
                        else np.full(a.shape[:2], 255, np.uint8),
                        M,
                        (w, h),
                    ),
                )
            )
        t = np.float32(np.array(s.t) * [R.shape[1], R.shape[0]])[:, None]
        tr = cv2.fillPoly(np.zeros((h, w), np.uint8), [np.int32(cv2.perspectiveTransform(t, Q)[:, 0])], 255)
        tr = cv2.dilate(tr, np.ones((5, 5), np.uint8)) > 0
        for i, f in enumerate(F):
            o = X[i][0].astype(np.float32)
            done = X[i][1] > 0
            for j in s.se:
                if j == i or done.all():
                    continue
                k = (~done) & (X[j][2] > 0) & ~tr
                g = cv2.GaussianBlur(cv2.dilate(k.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.0)[..., None] * (~tr)[..., None]
                o = o * (1 - g) + X[j][0] * g
                done |= k
            remaining = (~done) & ~tr
            o = np.clip(o, 0, 255).astype(np.uint8)
            o = cv2.inpaint(o, cv2.dilate(remaining.astype(np.uint8), np.ones((7, 7), np.uint8)), 6, cv2.INPAINT_TELEA) if remaining.any() else o
            cv2.imwrite(f, o)
        return F

    def image(s, t, d, W, H, under=None):
        F = s.prepare()
        b = s.beat(t)
        q = max(0, b) / s.per
        a = staging.load(F[s.ga[int(q) % len(s.ga)]])
        h = int(s.ha * H)
        a = cv2.resize(a, (int(h * s.ra), h), interpolation=cv2.INTER_AREA)
        f = (q % 1) * s.per * s.step
        return s.lay(s.backdrop(W, H, t, seed=s.seed), a, W / 2, H / 2, 2.0 * easing.damped_wobble(f, 2.2, 4) if b > 0 else 0)
