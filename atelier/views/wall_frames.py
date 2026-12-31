"""Photos seen through frames cut in a wall: panels separated by mullions, arched niches that open one by one.

    MullionedPanels   two or three photos fill the screen, separated by a stone mullion that casts its shadow on them;
                      they light up one after the other
    ArchedNiches      portraits in arched niches over a blurred photo of a wall, each ringed with two painted lines and
                      dots; they open one by one, in a circle growing from their centre

A look gives its stone (`rock`), its paint, its grade (`finish`) and its place name (`label`).
"""

import math

import cv2
import numpy as np

from atelier.core import engine, photos
from atelier.core.engine import smooth, ease_out
from atelier.framing import window
from atelier.textures import engraving

# layouts of mullioned panels: (x, y, width, height) as fractions of the screen
PANELS = {
    "2": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)],
    "2g": [(0, 0, 0.60, 1), (0.60, 0, 0.40, 1)],
    "2d": [(0, 0, 0.40, 1), (0.40, 0, 0.60, 1)],
    "3": [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)],
    "3g": [(0, 0, 0.60, 1), (0.60, 0, 0.40, 0.5), (0.60, 0.5, 0.40, 0.5)],
    "3d": [(0, 0, 0.40, 0.5), (0, 0.5, 0.40, 0.5), (0.40, 0, 0.60, 1)],
}


class _Framed:
    def fit(s, n, W, H, z=1.0, anchor=None):
        """the photo filling a W x H panel"""
        return window.fitted(n, W, H, z, anchor)

    def finish(s, o):
        return o

    def label(s, o, t, re):
        """the place name: t seconds into the shot, `re` seconds before it must be gone"""
        return o

    def base(s, W, H):
        return None


class MullionedPanels(_Framed):
    """Twin windows cut in the rock: two or three photos separated by a stone mullion that casts its shadow on them; they light up one after the other.

    ns = the photos; grille = a key of `layouts` (by default the number of photos); anchors, zooms = {photo: …}.
    """

    layouts = PANELS

    def __init__(s, ns, grid=None, tr=None, fr=None, anchors=None, zooms=None, step=0.6):
        s.ns, s.g, s.tr, s.fr, s.anchors, s.zooms, s.step = list(ns), s.layouts[grid or str(len(ns))], tr, fr, anchors or {}, zooms or {}, step
        s._c = {}

    def rock(s, H, W, seed, q):
        """the stone of the mullions, float BGR (see `textures.stone`)"""
        raise NotImplementedError

    def rects(s, W, H):
        """the panels in pixels: (x0, y0, x1, y1), a mullion between two panels, a narrower jamb along the edges"""
        b, e = int(H * 0.046), int(H * 0.024)
        R = []
        for x, y, w, h in s.g:
            x0 = int(x * W) + (e if x < 0.001 else b // 2)
            x1 = int((x + w) * W) - (e if x + w > 0.999 else b // 2)
            y0 = int(y * H) + (e if y < 0.001 else b // 2)
            y1 = int((y + h) * H) - (e if y + h > 0.999 else b // 2)
            R.append((x0, y0, x1, y1))
        return R

    def _prep(s, W, H):
        if (W, H) not in s._c:
            R = s.rects(W, H)
            m = np.ones((H, W), np.float32)
            for x0, y0, x1, y1 in R:
                cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 0.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), 1.0)
            s._c = {(W, H): (R, m, s.rock(H, W, 8, H / 720) * 0.92)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, under=None):
        R, m, pi = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        o = np.zeros((H, W, 3), np.float32)
        for i, (n, (x0, y0, x1, y1)) in enumerate(zip(s.ns, R)):
            e = smooth((t - 0.05 - i * 0.16) / 0.35)
            a = s.fit(n, x1 - x0, y1 - y0, s.zooms.get(n, 1.0) * (1.0 + 0.05 * u), s.anchors.get(n))
            o[y0:y1, x0:x1] = a.astype(np.float32) * (0.12 + 0.88 * e)
        o = engraving.emboss(o, m, -2.2, H * 0.012, shade=0.55, lum=0.0)
        st = engraving.emboss(pi, m, -2.2, H * 0.006, shade=0.0, lum=0.35)
        o = o * (1 - m[..., None]) + st * m[..., None]
        return s.label(s.finish(np.clip(o, 0, 255).astype(np.uint8)), t, d - t)


def arch(w, h):
    """Mask (uint8) of a niche w x h: a rectangle under a half-circle."""
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (0, w // 2), (w, h), 255, -1)
    cv2.circle(m, (w // 2, w // 2), w // 2, 255, -1)
    return m


def opening_circle(x, y, cx, cy, R, e, edge=0.03, grow=1.1, full=1):
    """Mask of a circle that grows from (cx, cy) to radius R * grow as e goes 0 -> 1; `full` is added once it is open, so that nothing is left out."""
    return np.clip((R * e * grow - np.hypot(x - cx, y - cy)) / (R * edge) + (full if e >= 1 else 0), 0, 1)


class ArchedNiches(_Framed):
    """Portraits in niches carved in the wall of the photo background_name, each ringed with two painted lines and a row of dots; they open one by one.

    ns = the portraits; step = seconds between two openings; anchors, zooms = {photo: …}.
    """

    paint = (52, 58, 168)  # BGR

    def __init__(s, background_name, ns, step=0.6, tr=None, fr=None, anchors=None, zooms=None):
        s.nf, s.ns, s.step, s.tr, s.fr, s.anchors, s.zooms = background_name, ns, step, tr, fr, anchors or {}, zooms or {}
        s._c = {}

    def _prep(s, W, H):
        if (W, H) in s._c:
            return s._c[(W, H)]
        background = cv2.GaussianBlur(s.fit(s.nf, W, H), (0, 0), 1.5 * H / 720).astype(np.float32) * 0.90
        n = len(s.ns)
        w = int(min(W * 0.23, W * 0.84 / n))
        h = int(w * 1.38)
        L = []
        red = s.paint
        for i, nn in enumerate(s.ns):
            x0 = int(W * (i + 0.5) / n - w / 2)
            y0 = int(H * 0.50 - h / 2)
            m = arch(w, h)
            ph = photos.photo(nn, int(max(W, H) * 1.5))
            fx, fy, _ = photos.framing(nn, ph.shape[1] / ph.shape[0])
            # a little room above the heads: the top of the niche is rounded
            p = s.fit(nn, w, h, s.zooms.get(nn, 1.0), s.anchors.get(nn) or (fx, fy - 0.05)).astype(np.float32)
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            om = np.clip(dist / (w * 0.14), 0, 1) ** 0.6
            om[: h // 2] *= np.clip(dist[: h // 2] / (w * 0.26), 0.40, 1)
            p *= (0.40 + 0.60 * om)[..., None]
            ov = background.copy()
            mm = np.zeros((H, W), np.float32)
            mm[y0 : y0 + h, x0 : x0 + w] = m.astype(np.float32) / 255
            ov[y0 : y0 + h, x0 : x0 + w] = ov[y0 : y0 + h, x0 : x0 + w] * (1 - mm[y0 : y0 + h, x0 : x0 + w, None]) + p * mm[y0 : y0 + h, x0 : x0 + w, None]
            b = int(w * 0.16)
            cnt, _ = cv2.findContours(cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = cnt[0][:, 0, :] + (x0 - b, y0 - b)
            drawn = ov.copy()
            ctr = np.array([x0 + w / 2, y0 + h * 0.55])
            radius = math.hypot(w, h) * 0.80
            ep = max(2, int(w * 0.014))
            for kk, offset in enumerate((0.035, 0.095)):  # two painted lines, and dots between them
                c2 = np.int32(ctr + (c - ctr) * (1 + offset * (0.9 if kk else 1.6)))
                cv2.polylines(drawn, [c2], True, red, ep if kk else ep + 1, cv2.LINE_AA)
            for k in range(0, len(c), max(10, int(w * 0.075))):
                pt = ctr + (c[k] - ctr) * 1.105
                cv2.circle(drawn, (int(pt[0]), int(pt[1])), max(2, int(w * 0.013)), red, -1, cv2.LINE_AA)
            ov = ov * 0.12 + drawn * 0.88
            zone = np.zeros((H, W), np.float32)
            cv2.rectangle(zone, (int(x0 - w * 0.22), int(y0 - w * 0.22)), (int(x0 + w * 1.22), int(y0 + h + w * 0.16)), 1.0, -1)
            L.append((ov, (x0 + w / 2, y0 + h / 2), radius, cv2.GaussianBlur(zone, (0, 0), 3)))
        s._c = {(W, H): (background, L)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, under=None):
        background, L = s._prep(W, H)
        o = background.copy()
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        for i, (ov, (cx, cy), R, zone) in enumerate(L):
            e = ease_out((t - 0.2 - i * s.step) / 0.35, 2)
            if e <= 0:
                continue
            k = (opening_circle(x, y, cx, cy, R, e) * zone)[..., None]  # each niche opens only inside its own zone
            o = o * (1 - k) + ov * k
        o = engine.zoomed(np.clip(o, 0, 255).astype(np.uint8), 1.0 + 0.03 * min(1.0, t / max(d, 0.1)))
        return s.label(s.finish(o), t, d - t)
