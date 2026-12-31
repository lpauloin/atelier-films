"""Embroidery drawn stitch by stitch: a layer of straight stitches with their sewing order, satin-stitch lettering, the needle and its glint.

    line_width(t, q)                 OpenCV thickness that keeps its proportion in an image q times larger
    Layer(W, H)                      stitches accumulate in it; `done()` gives colours, opacity, order and shadow
    lay(o, layer, e)                 the stitches sewn so far, laid on an image
    satin_word(txt, taille, coul…)   a word in satin stitch; put_word(o, word, x, y, e) sews it from left to right
    needle(o, x, y, ang, lon, leve, t), sparkle(o, x, y, r, a)

Sizes are those of a 720-line frame, scaled by H / 720 by the callers. Used by `embroidered_map`; the lacquer-and-silk
theme also sews its `coudre` transition with the needle.
"""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from atelier.core import engine
from atelier.core.photos import coller


def _mix(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


def line_width(t, q):
    """OpenCV line thickness that gives, in an image q times larger, the same proportion as the integer thickness t; q <= 1: unchanged.

    (OpenCV draws a line of thickness 6 as 7.3 pixels wide: thicknesses do not scale by simple multiplication.)
    """
    if q <= 1:
        return t
    e = 1.35 if t == 1 else 2 * ((t + 1) // 2) + 1.36
    return max(1, 2 * int(round((e * q - 1.36) / 2)))


class Layer:
    """Embroidery layer W x H drawn stitch by stitch: colour, opacity, shadow and sewing order of every pixel; k = supersampling.

    `stitch(x0, y0, x1, y1, coul, ep, ordre, relief)` sews one straight stitch of thickness ep (in pixels of a
    720-line frame times H / 720); `ordre` is when it is sewn (0 first; `lay(o, layer, e)` shows the stitches up to e).
    `done()` returns the four arrays at W x H: c (colours), a (opacity), o (order), om (shadow).
    """

    def __init__(s, W, H, k=2):
        s.W, s.H, s.k = W, H, k
        s.c = np.zeros((H * k, W * k, 3), np.uint8)
        s.a = np.zeros((H * k, W * k), np.uint8)
        s.o = np.ones((H * k, W * k), np.float32) * 9
        s.om = np.zeros((H * k, W * k), np.uint8)

    def stitch(s, x0, y0, x1, y1, coul, ep, ordre=0.0, relief=1.0):
        k = s.k
        f = 16
        P = lambda x, y: (int(x * k * f), int(y * k * f))
        z = s.H / 720
        e = max(1, int(round(ep / z * k)))
        E = lambda v: line_width(v, z)
        c = np.array(coul, float)
        A, B = P(x0, y0), P(x1, y1)
        q = lambda u: P(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)
        d = 0.38 * ep
        cv2.line(s.om, P(x0 + d, y0 + d * 1.5), P(x1 + d, y1 + d * 1.5), int(120 * relief), E(e), cv2.LINE_AA, 4)
        cv2.line(s.c, A, B, tuple(float(v) for v in c * 0.70), E(e + 1), cv2.LINE_8, 4)
        cv2.line(s.c, A, B, tuple(float(v) for v in c), E(max(1, e - 1)), cv2.LINE_AA, 4)
        cv2.line(s.c, q(0.22), q(0.72), tuple(float(v) for v in np.minimum(255, c * 1.16 + 26)), E(max(1, e // 3)), cv2.LINE_AA, 4)
        cv2.line(s.a, A, B, 255, E(e), cv2.LINE_AA, 4)
        cv2.line(s.o, A, B, float(ordre), E(e + 1), cv2.LINE_8, 4)

    def done(s):
        z = lambda a, i=cv2.INTER_AREA: cv2.resize(a, (s.W, s.H), interpolation=i)
        return dict(c=z(s.c), a=z(s.a), o=z(s.o, cv2.INTER_NEAREST), om=cv2.GaussianBlur(z(s.om), (0, 0), max(0.6, s.H / 720 * 1.1)))

    point, fini = stitch, done  # names from before the translation


def lay(o, L, e=9.0):
    """Lays onto o (float image) the stitches of the layer L (the dict of `Layer.done`) already sewn (order <= e); -> the image."""
    m = (L["o"] <= e).astype(np.float32)
    a = L["a"].astype(np.float32) / 255 * m
    o *= (1 - L["om"].astype(np.float32) / 255 * m * 0.75)[..., None]
    return _mix(o, L["c"].astype(np.float32), a)


def satin_word(txt, taille, coul, nom="bask", ep=1.5, k=3, cerne=None):
    """A word embroidered in satin stitch: tight slanted hatching, darkened edge, a thread shadow. -> premultiplied BGRA float image.

    taille = height of the letters in pixels; coul = thread (BGR); nom = font name of the engine; ep = width of a
    hatch; k = supersampling; cerne = colour of a pale outline that keeps the word readable over stitches.
    """
    f = engine.font(nom, taille * k)
    w = int(f.getlength(txt)) + int(taille * k * 0.5)
    h = int(taille * k * 1.7)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((w / 2, h * 0.52), txt, 255, font=f, anchor="mm", stroke_width=max(1, int(taille * k * 0.012)), stroke_fill=255)
    m = np.asarray(im)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (X * 0.50 + Y) / (ep * k)
    g = 0.80 + 0.30 * np.abs(np.sin(u * math.pi))
    r = np.random.default_rng(5).uniform(0.90, 1.10, int(u.max()) + 3)
    g = g * r[u.astype(int)]
    di = np.clip(cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 3) / (taille * k * 0.045), 0, 1)
    g = g * (0.70 + 0.36 * di)
    c = np.clip(np.array(coul, np.float32)[None, None] * g[..., None] + (di * np.clip(g - 0.95, 0, 1) * 90)[..., None], 0, 255)
    om = cv2.GaussianBlur(np.roll(m, (int(k * 1.6), int(k * 1.1)), (0, 1)), (0, 0), k * 1.3).astype(np.float32) / 255 * 0.6
    a = m.astype(np.float32) / 255
    p = np.dstack([c * a[..., None], 255 * (a + om * (1 - a))])
    if cerne:
        j = (
            cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(taille * k * 0.20) | 1,) * 2)), (0, 0), k * 0.7).astype(np.float32)
            / 255
            * 0.93
        )
        p = np.dstack([p[..., :3] + np.array(cerne, np.float32) * (j * (1 - a))[..., None], 255 * (a + j * (1 - a))])
    return cv2.resize(p, (w // k, h // k), interpolation=cv2.INTER_AREA)


def put_word(o, p, x, y, e=1.0):
    """Lays the word p (from `satin_word`) onto o (float image), centred on (x, y); e = fraction already sewn, from left to right. -> o"""
    h, w = p.shape[:2]
    X, Y = int(x - w / 2), int(y - h / 2)
    H, W = o.shape[:2]
    a0, a1, b0, b1 = max(0, X), min(W, X + w), max(0, Y), min(H, Y + h)
    if a1 <= a0 or b1 <= b0 or e <= 0:
        return o
    q = p[b0 - Y : b1 - Y, a0 - X : a1 - X]
    if e < 1:
        q = q * np.clip((e * (w + 20) - 10 - np.arange(a0 - X, a1 - X)) / 6.0, 0, 1)[None, :, None]
    r = o[b0:b1, a0:a1]
    r[:] = r * (1 - q[..., 3:] / 255) + q[..., :3]
    return o


def needle(o, x, y, ang, lon, leve, t):
    """A steel needle drawn on o (uint8): tip at (x, y), eye at the back, pointing along the angle `ang`, `lon` pixels long; leve = height above the cloth (its shadow); a glint runs along it with the time t. -> o"""
    H, W = o.shape[:2]
    k = 4
    R = int(lon * 1.25) + 6
    h = 2 * R
    c = np.zeros((h * k, h * k), np.float32)
    m = np.zeros((h * k, h * k), np.uint8)
    ca, sa = math.cos(ang), math.sin(ang)
    P = lambda u, v: (int((R + (-u * ca - v * sa)) * k * 16), int((R + (-u * sa + v * ca)) * k * 16))
    b = lon * 0.036
    pts = [
        P(0, 0),
        P(lon * 0.18, b * 0.75),
        P(lon * 0.55, b),
        P(lon * 0.90, b * 1.15),
        P(lon, b * 0.5),
        P(lon, -b * 0.5),
        P(lon * 0.90, -b * 1.15),
        P(lon * 0.55, -b),
        P(lon * 0.18, -b * 0.75),
    ]
    cv2.fillPoly(m, [np.int32(pts)], 255, cv2.LINE_AA, 4)
    cv2.line(m, P(lon * 0.86, 0), P(lon * 0.95, 0), 0, max(1, int(b * 0.55 * k)), cv2.LINE_AA, 4)
    Y, X = np.mgrid[0 : h * k, 0 : h * k].astype(np.float32)
    u = -((X / k - R) * ca + (Y / k - R) * sa) / lon
    v = (-(X / k - R) * sa + (Y / k - R) * ca) / b
    g = 118 + 95 * np.exp(-(((v + 0.25) / 0.35) ** 2)) - 40 * np.clip(v, 0, 1) + 150 * np.exp(-(((u - ((t * 0.55) % 1.6 - 0.3)) / 0.07) ** 2))
    g = cv2.resize(g, (h, h), interpolation=cv2.INTER_AREA)
    mm = cv2.resize(m, (h, h), interpolation=cv2.INTER_AREA)
    X0, Y0 = int(x - R), int(y - R)
    q = _u8(np.stack([g * 1.04, g, g * 0.97], -1))
    coller(o, np.zeros_like(q), cv2.convertScaleAbs(cv2.GaussianBlur(mm, (0, 0), 1 + leve * 0.16), alpha=0.5), X0 + int(leve * 0.6), Y0 + int(leve))
    coller(o, q, mm, X0, Y0)
    e = (math.sin(t * 5.2) * 0.5 + 0.5) ** 6
    u = 0.28 + 0.4 * ((t * 0.37) % 1)
    X, Y = x - u * lon * ca, y - u * lon * sa
    return sparkle(o, X, Y, H * 0.042 * e, e)


def sparkle(o, x, y, r, a):
    """A four-branched glint of radius r and strength a (0..1) added to o (uint8) at (x, y). -> o"""
    if r < 2 or a < 0.03:
        return o
    H, W = o.shape[:2]
    R = int(r) + 1
    x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R), max(0, int(y) - R), min(H, int(y) + R)
    if x1 <= x0 or y1 <= y0:
        return o
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = np.abs(X - x) / r, np.abs(Y - y) / r
    g = np.clip(1 - dx, 0, 1) ** 2 * np.exp(-dy * 26) + np.clip(1 - dy, 0, 1) ** 2 * np.exp(-dx * 26) + np.exp(-(dx**2 + dy**2) * 60)
    q = o[y0:y1, x0:x1]
    q[:] = _u8(q + (255 - q.astype(np.float32)) * np.clip(g * a, 0, 1)[..., None])
    return o
