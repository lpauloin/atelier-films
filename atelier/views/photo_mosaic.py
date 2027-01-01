"""The pull-back of a photo mosaic: we leave one full-frame photo, pull back, and it was only one tile among a thousand that draw another photo.

PhotoMosaic      the tiles are chosen around two views of a theme and kept as sheets; the target view comes out sharp at the end
LevelledMosaic   every landscape photo of the film draws the target; the mosaic is built once, as levels of detail, by
                 `prepare()`, so that the pull-back stays sharp from one photo to thousands, and the tiles take the exact
                 colours of the target as they shrink
"""

import functools
import json
import math
import os

import cv2
import numpy as np

from atelier.compose.easing import step_between
from atelier.core import photos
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


# ---------------------------------------------------------------- every photo of the film, built once as levels of detail
class LevelledMosaic:
    """LevelledMosaic(target, departure, G): the shot leaves the photo `departure` and pulls back until G x G photos draw `target`.

    target = the image drawn by the mosaic: the name of a photo, or the path of an image; departure = the photo the
    shot starts on, full frame (the tile in the middle); G = tiles per side; hold = seconds on the starting photo;
    end = seconds on the whole mosaic. `prepare()` builds the levels once in <film>/work/mosaic (a few minutes): call
    it before the first render, and again after changing a setting.
    """

    folder = "work/mosaic"

    def __init__(s, target, departure, G=48, hold=1.2, end=2.5):
        s.target, s.departure, s.G, s.hold, s.end = target, departure, G, hold, end
        s.d = f"{D}/{s.folder}"

    def base(s, W, H):
        return None

    def pool(s, avoid=()):
        """The photos that may be tiles: landscape format, not the ugliest ones (`beauty` of the index), none of `avoid`."""
        X = photos.IDX
        return [n for n in X if n in photos.FILES and n not in avoid and X[n].get("w", 2) >= X[n].get("h", 1) and X[n].get("beauty", 0) > -0.2]

    def prepare(s, avoid=()):
        """Choose a photo for every tile and write the levels: level 0 holds the whole mosaic in small tiles, each next level the central tiles twice as large."""
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image, ImageOps

        G = s.G
        os.makedirs(s.d, exist_ok=True)
        N = s.pool(avoid)

        def small(n):
            f = f"{s.d}/v_{n}.jpg"
            if not os.path.exists(f):
                im = ImageOps.exif_transpose(Image.open(f"{D}/originals/{photos.FILES[n]}")).convert("RGB")
                a = np.asarray(ImageOps.fit(im, (320, 180), Image.LANCZOS, centering=(0.5, 0.42)))[..., ::-1]
                cv2.imwrite(f, a, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return cv2.imread(f)

        with ThreadPoolExecutor(6) as ex:
            V = dict(zip(N, ex.map(small, N)))
        T = photos.photo(s.target, 3840) if "/" not in s.target else cv2.imread(s.target)
        h, w = T.shape[:2]
        hh = int(w * 9 / 16)
        y0 = max(0, (h - hh) // 2)
        T = cv2.resize(T[y0 : y0 + hh], (G * 32, G * 18), interpolation=cv2.INTER_AREA)

        def lab(a):
            return cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

        ft = lab(cv2.resize(T, (G * 3, G * 2), interpolation=cv2.INTER_AREA)).reshape(G, 2, G, 3, 3).transpose(0, 2, 1, 3, 4).reshape(G * G, -1)
        fv = np.stack([lab(cv2.resize(V[n], (3, 2), interpolation=cv2.INTER_AREA)).ravel() for n in N])
        C = ((ft[:, None] - fv[None]) ** 2).sum(-1)
        use = np.zeros(len(N))
        r = np.random.default_rng(1)
        g_ = np.empty((G, G), int)
        g_[:] = -1
        for c in r.permutation(G * G):  # closest colours in six patches, a photo used often costs more, never the same photo nearby
            y, x = divmod(c, G)
            pr = g_[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5]
            k = C[c] * (1 + 0.35 * use) + 900 * use
            k = k.copy()
            k[pr[pr >= 0]] += 1e9
            j = int(np.argmin(k))
            g_[y, x] = j
            use[j] += 1
        average = cv2.resize(T, (G, G), interpolation=cv2.INTER_AREA).astype(np.float32)
        M = np.zeros((G, G, 3), np.float32)
        levels = []
        for e in range(6):
            px = 7680 // (G >> e) if (G >> e) >= 1 else 7680
            m = min(G, (G >> e) + 2 if e else G)
            a0 = max(0, G // 2 - m // 2)
            a1 = min(G, a0 + m)
            O = np.zeros(((a1 - a0) * px * 9 // 16, (a1 - a0) * px, 3), np.uint8)
            ph = px * 9 // 16
            for y in range(a0, a1):
                for x in range(a0, a1):
                    if (y, x) == (G // 2, G // 2):
                        im = photos.photo(s.departure, max(480, int(px * 1.02)))
                        q = im.shape
                        hq = int(q[1] * 9 / 16)
                        yq = max(0, (q[0] - hq) // 2)
                        im = im[yq : yq + hq]
                    elif px <= 320:
                        im = V[N[g_[y, x]]]
                    else:
                        im = photos.photo(N[g_[y, x]], px)
                        q = im.shape
                        hq = min(q[0], int(q[1] * 9 / 16))
                        yq = int((q[0] - hq) * 0.42)
                        im = im[yq : yq + hq]
                    im = cv2.resize(im, (px, ph), interpolation=cv2.INTER_AREA if im.shape[1] > px else cv2.INTER_CUBIC)
                    O[(y - a0) * ph : (y - a0 + 1) * ph, (x - a0) * px : (x - a0 + 1) * px] = im
                    if e == 0:
                        M[y, x] = im.reshape(-1, 3).mean(0)
            cv2.imwrite(f"{s.d}/level{e}.jpg", O, [cv2.IMWRITE_JPEG_QUALITY, 92])
            levels.append([a0, a1, px])
            print("level", e, O.shape, flush=True)
            if (G >> e) <= 1:
                break
        np.save(s.d + "/offset.npy", average - M)  # what each tile lacks to have the colour of the target
        cv2.imwrite(s.d + "/target.png", T)
        with open(s.d + "/ok.json", "w") as f:
            json.dump({"levels": levels, "G": G, "target": s.target, "departure": s.departure}, f)

    def image(s, t, d, W, H, under=None):
        J = _mosaic_meta(s.d)
        G = s.G
        u = np.clip((t - 0.25 - s.hold) / max(0.1, d - 0.5 - s.hold - s.end), 0, 1)
        u = 0.5 * u + 0.5 * u * u * (3 - 2 * u)
        v = math.exp(math.log(G) * float(u) + math.log(0.985) * (1 - float(u)))  # number of tiles seen across the width
        c0 = G // 2 + 0.5
        k = smooth(v / G * 1.0) if v < G else 1.0
        cx = c0 + (G / 2 - c0) * k
        v = min(v, G)
        e = 0
        while e + 1 < len(J["levels"]) and (J["levels"][e + 1][1] - J["levels"][e + 1][0]) / 2 - abs(cx - c0) - 0.5 >= v / 2:
            e += 1
        a0, a1, px = J["levels"][e]
        I = _mosaic_level(s.d, e)
        sc = W / v / px
        ph = px * 9 // 16
        M = np.float32([[sc, 0, W / 2 - (cx - a0) * px * sc], [0, sc, H / 2 - (cx - a0) * ph * sc]])
        o = cv2.warpAffine(I, M, (W, H), flags=cv2.INTER_AREA if sc < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        f = float(step_between(np.float32(math.log(max(v, 1)) / math.log(G)), 0.22, 0.92)) * 0.82
        if f > 0:
            q = W / v
            M = np.float32([[q, 0, W / 2 - cx * q], [0, q * 9 / 16, H / 2 - cx * q * 9 / 16]])
            Dq = cv2.warpAffine(_mosaic_offset(s.d), M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            g = float(step_between(np.float32(v / G), 0.45, 1.0)) * 0.46
            o = o.astype(np.float32) + Dq * f
            if g > 0:
                M = np.float32([[q / 32, 0, W / 2 - cx * q], [0, q / 32, H / 2 - cx * q * 9 / 16]])
                C_ = cv2.warpAffine(_mosaic_target(s.d), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                o = o * (1 - g) + C_ * g
            o = np.clip(o, 0, 255).astype(np.uint8)
        return o


@functools.lru_cache(2)
def _mosaic_meta(d):
    with open(d + "/ok.json") as f:
        return json.load(f)


@functools.lru_cache(2)
def _mosaic_level(d, e):
    return cv2.imread(f"{d}/level{e}.jpg")


@functools.lru_cache(2)
def _mosaic_offset(d):
    return np.load(d + "/offset.npy").astype(np.float32)


@functools.lru_cache(2)
def _mosaic_target(d):
    return cv2.imread(d + "/target.png")
