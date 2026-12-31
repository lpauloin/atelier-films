"""Stage and cinema business: a pleated curtain closes and opens, a clapperboard snaps shut, the film slips in the gate."""

import math

import cv2
import numpy as np

from atelier.compose import paste
from atelier.core.engine import smooth


def pleated_curtain(W, H, colour=(36, 31, 143), trim=None):
    """Half a stage curtain, H x (W/2 + 2): vertical pleats in `colour` (BGR), darker towards the floor.

    trim(image, mask float 0..1) -> image lays a braid along the inner edge and near the hem (gold…); None: no braid.
    """
    lw = W // 2 + 2
    xs = np.arange(lw, dtype=np.float32)
    pleats = (0.55 + 0.45 * np.cos(xs / lw * math.pi * 13.0)) * (0.70 + 0.30 * np.cos(xs / lw * math.pi * 3.1 + 1.0))
    r = np.array(colour, np.float32)[None, None, :] * (0.42 + 0.75 * pleats)[None, :, None] * np.ones((H, 1, 1), np.float32)
    r *= np.linspace(1.05, 0.80, H, dtype=np.float32)[:, None, None]
    r = np.clip(r, 0, 255).astype(np.uint8)
    e = max(3, H // 90)
    m = np.zeros((H, lw), np.float32)
    m[:, lw - 3 * e : lw - e] = 1
    m[H - 5 * e : H - 3 * e, :] = 1
    return trim(r, m) if trim else r


def curtain(A, B, e, half):
    """The stage curtain closes on A then opens on B. half = one half of the curtain (see `pleated_curtain`), its inner edge on the right."""
    H, W = A.shape[:2]
    lw = half.shape[1]
    f = smooth(e / 0.42) if e < 0.5 else 1 - smooth((e - 0.58) / 0.42)
    o = (A if e < 0.5 else B).copy()
    k = int(lw * f)
    if k > 0:
        o[:, :k] = half[:, lw - k :]
        o[:, W - k :] = half[:, lw - k :][:, ::-1]
    return o


def _ringing(x, f=9.0, a=5.0):
    """a damped oscillation that starts at 0: the jolt after a snap"""
    return 0.0 if x <= 0 else math.exp(-a * x) * math.sin(2 * math.pi * f * x)


def clapperboard(A, B, e, slat):
    """Two striped slats close like scissors on A, snap shut (the frame jolts), and B is there.

    slat(W, h) -> the striped slat, h pixels high and wider than the frame, hinged on its left end.
    """
    H, W = A.shape[:2]
    f = 0.42
    h = int(0.15 * H)
    b = slat(W, h)
    u = min(1, e / f) ** 2.2
    v = smooth((e - f) / (1 - f)) if e > f else 0
    o = (A if e < f else B).copy()
    if e >= f:
        q = int(0.02 * H * _ringing((e - f) * 1.2, 5, 6))
        o = np.roll(o, q, 0) if q else o
    for si in (-1, 1):  # top then bottom: hinge on the left
        an = -si * ((1 - u) * 34 if e < f else v * 46)
        M = cv2.getRotationMatrix2D((0, h / 2), -an, 1)
        M[0, 2] -= 0.1 * W
        M[1, 2] += H / 2 + si * h / 2 - h / 2
        paste.paste_print(o, b, M)
    return o


def film_slip(A, B, e):
    """Reel change: the film slips out of the gate, runs upwards with the black bar between two frames, then locks back in with a small bounce."""
    H, W = A.shape[:2]
    g = int(0.05 * H)
    x = 1 - math.exp(-6 * e) * math.cos(9 * e) if e < 1 else 1.0
    y = int(np.clip(x, 0, 1.06) * (H + g))
    T = np.vstack([A, np.zeros((g, W, 3), np.uint8), B, np.zeros((g, W, 3), np.uint8), B[: H // 8]])
    o = T[y : y + H]
    v = int(0.10 * H * max(0, 1 - e * 1.6))
    return cv2.blur(o, (1, v | 1)) if v > 2 else o.copy()
