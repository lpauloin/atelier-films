"""The opening of a photo taken from inside, against the light: its mask, and views that dive through it into another photo.

    opening_mask(a, c, q)   mask of the opening of the photo `a`, found by brightness, by darkness or from an outline
    control_sheet(…)        every photo with its mask in red, to check the settings
    DiveThrough             the opening first shows its own landscape, then another photo, and the camera rushes into it
                            (the mask comes from `opening_mask`, with per-photo settings)
    BacklitDive             the same idea with no setting: the largest bright area of the frame is the opening
    covering, deepest, dive_matrix, rush, through
                            the geometry and the compositing of a dive, shared with `dive_through.DiveThrough`

Per-photo settings `c` (all optional): mode "bright" (bright area, the default), "dark" (dark area: a shaft) or "poly"
(outline given by hand, refined by GrabCut); seed = (x, y) a point inside the opening; threshold = brightness threshold (Otsu when
absent); green = True when dark green trees outside must count as outside; opening, closing, crop, blur = sizes of the
cleaning steps (pixels of a photo 1600 wide); filled = False keeps the holes of the mask; poly = [(x, y)…]; and for the
view: held = True (upright photo shown whole), centre = (x, y) of the framing, aim = (x, y) where the camera dives.
"""

import json
import math
import os

import cv2
import numpy as np

from atelier.core import photos
from atelier.core.engine import smooth
from atelier.framing import window


def settings_of(file):
    """{photo: settings} read from a JSON file (a sample: examples/openings_cappadocia.json); {} when the file does not exist. Keys starting with "_" are comments."""
    if not os.path.isfile(file):
        return {}
    return {n: c for n, c in json.load(open(file, encoding="utf-8")).items() if not n.startswith("_")}


def opening_mask(a, c, q=1.0):
    """Mask (float 0..1, size of `a`) of the opening of the photo `a` with the settings `c`; q = width of `a` / 1600."""
    h, w = a.shape[:2]
    mode = c.get("mode", "bright")
    if mode == "poly":
        pts = np.int32([[x * w, y * h] for x, y in c["poly"]])
        m0 = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m0, [pts], 255)
        k = int(26 * q) | 1
        gc = np.full((h, w), cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(m0, np.ones((k, k), np.uint8)) > 0] = cv2.GC_PR_BGD
        gc[m0 > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(m0, np.ones((k, k), np.uint8)) > 0] = cv2.GC_FGD
        s = cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(gc, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
        cv2.grabCut(s, g2, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        m = cv2.resize(((g2 == cv2.GC_FGD) | (g2 == cv2.GC_PR_FGD)).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR)
        m = (cv2.GaussianBlur(m, (0, 0), 3 * q) > 127).astype(np.uint8) * 255
    else:
        g = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 5 * q)
        se = c.get("threshold")
        if se is None:
            se, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = ((g > se) if mode == "bright" else (g < se)).astype(np.uint8) * 255
        if c.get("green"):  # the dark trees outside are green, the rock is brown
            f = cv2.GaussianBlur(a, (0, 0), 4 * q).astype(np.float32)
            m |= ((f[..., 1] > f[..., 2] * 1.06) & (f[..., 1] > f[..., 0] * 1.02) & (g > 12)).astype(np.uint8) * 255
        k = int(c.get("opening", 21) * q) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nb, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if nb < 2:
        return np.zeros((h, w), np.float32)
    gx, gy = c.get("seed", (None, None))
    i = lab[int(gy * h), int(gx * w)] if gx is not None else 0
    if i == 0:
        i = 1 + int(np.argmax(st[1:, 4]))
    m = (lab == i).astype(np.uint8) * 255
    if c.get("filled", True):
        k = int(c.get("closing", 31) * q) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = fill_holes(m)
    k = int(c.get("crop", 5) * q) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.GaussianBlur(m, (0, 0), c.get("blur", 2.2) * q).astype(np.float32) / 255


def fill_holes(m):
    """The mask `m` (uint8, 0 or 255) with its holes filled: what the outside cannot reach belongs to it."""
    h2 = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(h2, None, (0, 0), 255)
    return m | cv2.bitwise_not(h2[1:-1, 1:-1])


def control_sheet(ns, f, mask_of, read=None):
    """Writes the image `f`: each photo of `ns` with its mask `mask_of(n)` in red, four per row."""
    read = read or photos.photo
    R = []
    for n in ns:
        a = read(n, 1600)
        m = mask_of(n)
        o = a.astype(np.float32)
        o[..., 2] = o[..., 2] * (1 - 0.6 * m) + 255 * 0.6 * m
        o[..., 1] *= 1 - 0.5 * m
        h, w = a.shape[:2]
        k = min(640 / w, 480 / h)
        o = cv2.resize(o.astype(np.uint8), (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        b = np.zeros((480, 640, 3), np.uint8)
        b[: o.shape[0], : o.shape[1]] = o
        cv2.putText(b, n, (6, 470), 0, 0.6, (0, 255, 255), 2)
        R.append(b)
    R += [R[0] * 0] * (-len(R) % 4)
    cv2.imwrite(f, np.vstack([np.hstack(R[i : i + 4]) for i in range(0, len(R), 4)]), [1, 85])


# ---------- the geometry and the compositing of a dive through an opening


def rush(x):
    """The pace of a dive, x and the result from 0 to 1: it starts gently, rushes, settles."""
    return x**2.2 * (3 - 2 * x)


def covering(w, h, W, H, cx=0.5, cy=0.5):
    """The 2 x 3 matrix that lays a photo w x h over the frame W x H and covers it, the point (cx, cy) of the photo as near the centre as its edges allow."""
    S = max(W / w, H / h)
    tx = min(0, max(W - S * w, W / 2 - S * cx * w))
    ty = min(0, max(H - S * h, H / 2 - S * cy * h))
    return np.float32([[S, 0, tx], [0, S, ty]])


def deepest(m, M0, W, H, band=None):
    """Where the opening `m` (mask of the photo) is widest once the photo is laid by M0: -> (distance to its edge at each pixel of the frame, the largest one, its point).

    band = (a, b): the rows above a x H and below b x H are left out."""
    m0 = cv2.warpAffine(m, M0, (W, H), flags=cv2.INTER_AREA)
    dist = cv2.distanceTransform((m0 > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    if band:
        dist[: int(H * band[0])] = 0
        dist[int(H * band[1]) :] = 0
    _, rmax, _, ctr = cv2.minMaxLoc(dist)
    return dist, rmax, ctr


def dive_matrix(M0, c, ctr, e, zz):
    """The 3 x 3 matrix of the photo laid by M0 then enlarged zz times around the point c of the frame, c sliding to ctr as e goes from 0 to 1."""
    tx, ty = c + (ctr - c) * e - c * zz
    return np.float32([[zz, 0, tx], [0, zz, ty], [0, 0, 1]]) @ np.vstack([M0, [0, 0, 1]])


def through(rw, mw, dd, al, e, halo, H):
    """The inside `rw` and the place beyond `dd` (float32 images) seen through the opening `mw` (0..1), shown at opacity al: -> uint8 image.

    The inside darkens as the dive goes (e from 0 to 1) and the light of the place beyond spills a little over the edge of the opening (`halo`)."""
    k = (mw * al)[..., None]
    hal = cv2.GaussianBlur(mw, (0, 0), H / 30) * (1 - mw) * al
    rw = rw * (1.0 - 0.30 * e) + dd.mean((0, 1)) * halo * hal[..., None]
    return np.clip(rw * (1 - k) + dd * k, 0, 255).astype(np.uint8)


class _Dive:
    def fit(s, n, W, H, z=1.0, anchor=None):
        """the photo filling the frame"""
        return window.fitted(n, W, H, z, anchor)

    def finish(s, o):
        return o

    def label(s, o, t, re):
        """the place name: t seconds into the shot, `re` seconds before it must be gone"""
        return o

    def base(s, W, H):
        return None


class DiveThrough(_Dive):
    """Change of place by rushing into a real opening: the photo nr is taken from inside; its opening first shows its own landscape,
    then that of nd, and the camera dives in until nd fills the screen (the next shot picks up nd with a straight cut, start zoom 1.0).

    departure = when the other landscape appears (fraction of the shot). A look gives `settings(n)` and `opening(n)`, the
    mask of the opening of nr (any size: it is brought to the size of the photo).
    """

    def __init__(s, nr, nd, anchor=None, departure=0.16, tr=None, fr=None):
        s.nr, s.nd, s.anchor, s.departure, s.tr, s.fr = nr, nd, anchor, departure, tr, fr
        s._c = {}

    def settings(s, n):
        return {}

    def read(s, n, L):
        return photos.photo(n, L)

    def opening(s, n):
        return opening_mask(s.read(n, 1600), s.settings(n))

    def _prep(s, W, H):
        if (W, H) not in s._c:
            c = s.settings(s.nr)
            L = int(max(W, H) * 2.0)
            a = s.read(s.nr, L)
            m = s.opening(s.nr)
            h, w = a.shape[:2]
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            if c.get("held"):  # vertical photo: shown whole, the cave fades into black on the sides
                S = H / h
                tx, ty = (W - S * w) / 2, 0.0
                bx = int(w * 0.9)
                a = cv2.copyMakeBorder(a, 0, 0, bx, bx, cv2.BORDER_CONSTANT, value=[float(v) for v in (a[:, :8].mean((0, 1)) + a[:, -8:].mean((0, 1))) / 2])
                xx = np.abs(np.arange(a.shape[1], dtype=np.float32) - a.shape[1] / 2)
                fo = np.clip(1 - (xx - w * 0.40) / (w * 0.25), 0, 1) ** 1.6
                a = (a * fo[None, :, None]).astype(np.uint8)
                m = cv2.copyMakeBorder(m, 0, 0, bx, bx, cv2.BORDER_CONSTANT, value=0)
                tx -= S * bx
                M0 = np.float32([[S, 0, tx], [0, S, ty]])
            else:
                M0 = covering(w, h, W, H, *c.get("centre", (0.5, 0.5)))
            dist, rmax, ctr = deepest(m, M0, W, H, (0.06, 0.94))
            if c.get("aim"):
                ctr = (c["aim"][0] * W, c["aim"][1] * H)
                rmax = dist[int(ctr[1]), int(ctr[0])]
            Zf = math.hypot(W, H) / 2 / max(rmax, 6.0) * 1.35
            s._c = {(W, H): (a, m, M0, np.array(ctr, np.float32), Zf)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, under=None):
        a, m, M0, c, Zf = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        al = smooth((u - s.departure) / 0.14)
        e = min(1.0, max(0.0, (u - s.departure - 0.06) / (0.93 - s.departure - 0.06)))
        e = min(1.0, rush(e) if e < 1 else 1.0)
        z = math.exp(math.log(Zf) * e) * (1 + 0.05 * min(1.0, u / max(0.01, s.departure + 0.06)) * (1 - e))
        ctr = np.array([W / 2, H / 2], np.float32)

        def M(zz):
            return dive_matrix(M0, c, ctr, e, zz)[:2].astype(np.float32)

        fl = cv2.INTER_AREA if z * M0[0, 0] < 0.6 else cv2.INTER_LINEAR
        rw = cv2.warpAffine(a, M(z), (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        mw = cv2.warpAffine(m, M(z), (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        v = e * (1 - e) * 4  # speed: zoom blur on the rock
        if v > 0.08:
            for k in (1 + 0.035 * v, 1 + 0.07 * v):
                rw += cv2.warpAffine(a, M(z * k), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rw /= 3
        if e >= 1:
            mw[:] = 1.0
        dd = s.fit(s.nd, W, H, 1.0 + 0.20 * (1 - e) ** 1.5, s.anchor)
        zd = 1.0 + 0.20 * (1 - e) ** 1.5
        offset = (c - ctr) * 0.45 * (1 - e) ** 1.5
        offset = np.clip(offset, [-(zd - 1) / 2 * W, -(zd - 1) / 2 * H], [(zd - 1) / 2 * W, (zd - 1) / 2 * H])
        if abs(offset[0]) + abs(offset[1]) > 0.5:
            dd = cv2.warpAffine(dd, np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        o = through(rw, mw, dd.astype(np.float32), al, e, 0.35, H)
        return s.label(s.finish(o), t, (d - t) if u < 0.55 else 0.0)


class BacklitDive(_Dive):
    """Change of place through a real opening: the photo nr is taken from inside, against the light; its opening (the largest area
    brighter than `threshold`) first shows its own landscape, then that of nd, and the camera rushes into it."""

    def __init__(s, nr, nd, threshold=62, anchor=None):
        s.nr, s.nd, s.threshold, s.anchor = nr, nd, threshold, anchor
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            r = s.fit(s.nr, W, H)
            g = cv2.GaussianBlur(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), (0, 0), 6 * H / 720)
            m = (g > s.threshold).astype(np.uint8) * 255
            k = int(31 * H / 720) | 1
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) * 255
            k = int(41 * H / 720) | 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            m = fill_holes(m)
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            _, rmax, _, c = cv2.minMaxLoc(dist)
            m = cv2.GaussianBlur(cv2.erode(m, np.ones((7, 7), np.uint8)), (0, 0), 2.5 * H / 720).astype(np.float32) / 255
            s._c = {(W, H): (r, m, np.array(c, np.float32), math.hypot(W, H) / 2 / max(rmax, 8.0) * 1.6)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, under=None):
        r, m, c, Zf = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        a = smooth((u - 0.04) / 0.14)
        e = min(1.0, max(0.0, (u - 0.18) / 0.80)) ** 2.4
        z = math.exp(math.log(Zf) * e)
        ctr = np.array([W / 2, H / 2], np.float32)
        tx, ty = c + (ctr - c) * e - c * z
        M = np.float32([[z, 0, tx], [0, z, ty]])
        rw = cv2.warpAffine(r, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None] * a
        dd = s.fit(s.nd, W, H, 1.22 - 0.22 * e, s.anchor)
        dark = 1.0 - 0.35 * e
        return s.finish((rw * (1 - mw) * dark + dd * mw).astype(np.uint8))
