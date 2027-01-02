"""What is laid over a rendered flight or a rendered map, by the true camera: names with a stem, the dot "we are here", missing frames.

A library for the tools that finish rendered 3D frames (terrain/journey_map.py). Everything is in kilometres, in the
plane of the terrain (x east, y north, z up); image positions are counted from the top left corner of the image, the
centre of the first pixel at (0.5, 0.5).

    camera_at(keys, frame)            the camera [x, y, z, target x, target y, target z, focal mm] at a frame, from keys
                                      [frame, x, y, z, tx, ty, tz, focal]: straight between two keys (the tools that
                                      plan a flight write one key per frame)
    View(camera, W, H)                that camera looking at a W x H image: `o` its position, `f`, `r`, `u` forward, right
                                      and up, `k` the focal length over 36 mm
    view.project(points)              -> (image positions (n, 2), depth along the view (n)); a depth <= 0 is behind
    view_at(keys, frame, W, H)        View(camera_at(keys, frame), W, H)
    label(image, name, note, x, y, dx, stem, alpha, size, font)
                                      a name in white, a note after it in gold (an altitude), and a thin stem down to the
                                      place at (x, y); `dx`: shift of the name, in widths of the image; `stem`: height of
                                      the name above the place, in heights of the image (negative: below it)
    dot(image, p, scale, alpha, colour)   the ringed dot where the traveller is; `image` is a float array, written in place
    rendered(folder, n, W, H)         the rendered frame `iNNNN.jpg` of a folder at the size asked, or None if it is not there
    between(folder, n, W, H, reach)   a frame that was not rendered, rebuilt from its rendered neighbours by following
                                      the motion between them; at the edges each pixel comes from the neighbour that
                                      really sees the place

Renders are often computed one frame out of two or four: `between` fills the gaps. It suits a camera that moves little
between two rendered frames; a map seen from very high is better rebuilt through its camera (journey_map.ThreadMap).
This module needs no film; `label` reads the fonts of the engine settings.
"""

import os

import cv2
import numpy as np

from atelier.core import settings
from atelier.maps.map_labels import word

WHITE, GOLD = (255, 255, 255), (96, 208, 255)  # a name, and the note that follows it (BGR)
HERE = (34, 40, 232)  # the dot where the traveller is


def smoothstep(x, a, b):
    """Return 0 below a, 1 above b, a smooth rise between them (numbers or arrays)."""
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def camera_at(keys, frame):
    """Return the camera [x, y, z, tx, ty, tz, focal] at `frame`, straight between the two keys around it."""
    K = np.asarray(keys, float)
    return np.array([np.interp(frame, K[:, 0], K[:, i]) for i in range(1, 8)])


class View:
    """A camera looking at a W x H image: see the module docstring."""

    def __init__(self, camera, W, H):
        o, c = camera[:3], camera[3:6]
        f = c - o
        f = f / np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        r = r / np.linalg.norm(r)
        self.o, self.f, self.r, self.u, self.k, self.W, self.H = o, f, r, np.cross(r, f), camera[6] / 36, W, H

    def project(self, points):
        d = np.asarray(points, float) - self.o
        z = d @ self.f
        q = np.maximum(z, 1e-4)
        return np.stack([self.W / 2 + self.W * self.k * (d @ self.r) / q, self.H / 2 - self.W * self.k * (d @ self.u) / q], -1), z

    def rays(self):
        """Return the direction of every pixel centre, array (H, W, 3), not normalised: forward + x·right + y·up."""
        W, H = self.W, self.H
        X, Y = np.meshgrid(((np.arange(W) + 0.5) / W - 0.5) / self.k, (0.5 * H - np.arange(H) - 0.5) / W / self.k)
        return self.f + X[..., None] * self.r + Y[..., None] * self.u


def view_at(keys, frame, W, H):
    return View(camera_at(keys, frame), W, H)


def label(image, name, note, x, y, dx, stem, alpha, size=1.0, font=None):
    """Return the image with `name` (and `note` after it) written near the place at (x, y), joined to it by a stem.

    `alpha`: opacity; `size`: 1 = letters 4.6 % of the height of the image. The name never leaves the image: it is
    pushed back inside, and its stem follows.
    """
    H, W = image.shape[:2]
    font = font or settings.FONTS["demi"][:2]
    h = int(round(0.046 * H * size))
    e = W / 1280
    words = [word(name, h, font)] + ([word(note, h, font)] if note else [])
    widths = [a.shape[1] - 2 * m for a, _, m in words]
    total = sum(widths) + (h * 0.45 if note else 0)
    x0 = min(0.97 * W - total, max(0.03 * W, x + dx * W - total / 2))
    y0 = y - stem * H - (h if stem > 0 else 0)
    y0 = min(0.93 * H - h, max(0.05 * H, y0))
    f = image.astype(np.float32)
    yb = y0 + h * 1.12 if y0 < y else y0 - h * 0.12
    xb = min(x0 + total - h * 0.2, max(x0 + h * 0.2, x))
    c = np.zeros((H, W), np.float32)
    cv2.line(c, (int(xb * 8), int(yb * 8)), (int(x * 8), int(y * 8)), 1.0, max(1, round(1.5 * e)), cv2.LINE_AA, 3)
    cv2.circle(c, (int(x * 8), int(y * 8)), int(4 * e * 8), 1.0, -1, cv2.LINE_AA, 3)
    ya, yz = int(max(0, min(y, yb) - 8 * e)), int(min(H, max(y, yb) + 8 * e))
    xa, xz = int(max(0, min(x, xb) - 8 * e)), int(min(W, max(x, xb) + 8 * e))
    if yz > ya and xz > xa:
        A = c[ya:yz, xa:xz, None] * alpha * 0.95
        f[ya:yz, xa:xz] = f[ya:yz, xa:xz] * (1 - A) + np.float32((250, 250, 248)) * A
    for (a, shadow, m), wide, colour in zip(words, widths, (WHITE, GOLD)):
        X, Y = int(round(x0 - m)), int(round(y0 - m))
        i0, j0 = max(0, -Y), max(0, -X)
        i1, j1 = min(a.shape[0], H - Y), min(a.shape[1], W - X)
        z = f[Y + i0 : Y + i1, X + j0 : X + j1]
        A = shadow[i0:i1, j0:j1, None] * alpha
        z *= 1 - A
        A = a[i0:i1, j0:j1, None] * alpha
        z[:] = z * (1 - A) + np.float32(colour) * A
        x0 += wide + h * 0.45
    return np.clip(f, 0, 255).astype(np.uint8)


def dot(image, p, scale, alpha=1.0, colour=HERE, radii=(11.5, 9.6, 6.4), shadow=0.55):
    """Draw the dot where the traveller is at `p` into the float image, in place: a soft shadow, a white ring, the colour. Return the image.

    `scale`: 1 for an image 1280 pixels wide; `radii`: shadow, ring and dot, in pixels at that width; `shadow`: its strength.
    """
    H, W = image.shape[:2]
    r = int(34 * scale)
    x0, y0, x1, y1 = max(0, int(p[0]) - r), max(0, int(p[1]) - r), min(W, int(p[0]) + r), min(H, int(p[1]) + r)
    if x1 <= x0 or y1 <= y0:
        return image
    for radius, c, soft in ((radii[0] * scale, (0, 0, 0), True), (radii[1] * scale, (255, 255, 255), False), (radii[2] * scale, colour, False)):
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.circle(m, (int((p[0] - x0) * 8), int((p[1] - y0) * 8)), int(radius * 8), 1.0, -1, cv2.LINE_AA, 3)
        m = cv2.GaussianBlur(m, (0, 0), 4 * scale) * shadow if soft else m
        A = m[..., None] * alpha
        image[y0:y1, x0:x1] = image[y0:y1, x0:x1] * (1 - A) + np.float32(c) * A
    return image


def frame_file(folder, n):
    return f"{folder}/i{n:04d}.jpg"


def rendered(folder, n, W, H):
    """Return the rendered frame n of `folder` (iNNNN.jpg) as a W x H image, or None when it was not rendered."""
    f = frame_file(folder, n)
    if not os.path.exists(f):
        return None
    reduced = cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_8).shape[1] * 8 > W * 1.05
    return cv2.resize(cv2.imread(f), (W, H), interpolation=cv2.INTER_AREA if reduced else cv2.INTER_LANCZOS4)


def neighbours(folder, n, reach=8, first=None, last=None):
    """Return (a, b): the nearest rendered frames at or before n and at or after n, each within `reach` frames and inside [first, last]; None where there is none."""
    lo = n - reach if first is None else max(first, n - reach)
    hi = n + reach if last is None else min(last, n + reach)
    a = next((k for k in range(n, lo - 1, -1) if os.path.exists(frame_file(folder, k))), None)
    b = next((k for k in range(n, hi + 1) if os.path.exists(frame_file(folder, k))), None)
    return a, b


def between(folder, n, W, H, reach=8):
    """Return frame n of `folder`: the rendered one, or one rebuilt from its rendered neighbours (see the module docstring)."""
    o = rendered(folder, n, W, H)
    if o is not None:
        return o
    a, b = neighbours(folder, n, reach)
    if a is None or b is None:
        if a is None and b is None:
            raise SystemExit(f"{folder}: frame {n} was not rendered, nor any frame within {reach} of it")
        return rendered(folder, a if a is not None else b, W, H)
    A, B = rendered(folder, a, W, H), rendered(folder, b, W, H)
    u = (n - a) / (b - a)
    w = 960
    h = w * H // W
    grey = lambda x: cv2.cvtColor(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = grey(A), grey(B)
    F = cv2.resize(flow.calc(ga, gb, None), (W, H)) * (W / w)
    G = cv2.resize(flow.calc(gb, ga, None), (W, H)) * (W / w)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pa, pb = (X - u * F[..., 0], Y - u * F[..., 1]), (X - (1 - u) * G[..., 0], Y - (1 - u) * G[..., 1])
    A = cv2.remap(A, *pa, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    B = cv2.remap(B, *pb, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    e = W / 1280  # at the edge, the neighbour that really sees the place (else the last pixel stretches into streaks)
    inside = lambda p: np.clip(np.minimum(np.minimum(p[0], W - 1 - p[0]), np.minimum(p[1], H - 1 - p[1])) / (6 * e) + 0.1, 0, 1)
    wa, wb = ((1 - u) * inside(pa) + 1e-3)[..., None], (u * inside(pb) + 1e-3)[..., None]
    return np.clip((A * wa + B * wb) / (wa + wb), 0, 255).astype(np.uint8)
