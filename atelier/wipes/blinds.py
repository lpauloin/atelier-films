"""Strips of the frame turn or travel one after the other: falling shutters, a slatted blind that pivots, ribbons that weave the new image."""

import functools
import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core.engine import smooth, ease_out


def shutters(A, B, e, n=7):
    """n vertical shutters fall one after the other, alternating from the top and from the bottom."""
    H, W = A.shape[:2]
    o = A.copy()
    for i in range(n):
        k = int(H * ease_out((e * 1.55 - i * 0.55 / (n - 1)), 3))
        x0, x1 = W * i // n, W * (i + 1) // n
        if k <= 0:
            continue
        if i % 2:
            o[H - k :, x0:x1] = B[H - k :, x0:x1]
        else:
            o[:k, x0:x1] = B[:k, x0:x1]
    return o


@functools.lru_cache(2)
def slat(W, h):
    """Shading of one slat W x h: long fibres, darker towards its two edges (a multiplicative factor)."""
    r = np.random.default_rng(7)
    f = cv2.resize(r.random((max(6, h // 2), 24)).astype(np.float32), (W, h), interpolation=cv2.INTER_CUBIC)
    g = 0.80 + 0.32 * f
    g = g * (1 - 0.45 * np.abs(np.linspace(-1, 1, h))[:, None] ** 5)
    return g


def slat_blind(A, B, e, n=20, wood=(120, 186, 222), back=(30, 48, 66), cords=(70, 110, 150)):
    """A blind of n horizontal slats pivots in a wave, from top to bottom: A is on the front of the slats, B on their back.

    wood = colour (BGR) of a slat seen edge-on, back = what shows between the slats, cords = the four strings.
    """
    H, W = A.shape[:2]
    life = smooth(min(e, 1 - e) / 0.16)
    Y = np.linspace(0, H, n + 1).round().astype(int)
    o = np.zeros_like(A)
    o[:] = back
    o[:] = (o * np.linspace(1.5, 0.8, H)[:, None, None]).astype(np.uint8)
    for i in range(n):
        q = min(1.0, max(0.0, e * 1.75 - 0.75 * i / (n - 1)))
        a = math.pi * (q - math.sin(2 * math.pi * q) / (2 * math.pi))
        c = math.cos(a)
        y0, y1 = Y[i], Y[i + 1]
        h = y1 - y0
        k = max(1, int(round(h * abs(c) * (1 - 0.10 * life)))) if (life > 0.01) else h
        src = A if c > 0 else B
        z = 1 + 0.045 * math.sin(a)
        w2 = int(W * z)
        st = src[y0:y1]
        st = cv2.resize(st, (w2, k), interpolation=cv2.INTER_AREA)
        dx = (w2 - W) // 2
        st = st[:, dx : dx + W].astype(np.float32)
        g = cv2.resize(slat(W, h), (W, k), interpolation=cv2.INTER_AREA)
        lum = 0.50 + 0.50 * abs(c) + 0.75 * max(0.0, math.sin(a)) ** 6 * life
        wood_colour = np.array(wood, np.float32)
        tr = (1 - abs(c)) ** 1.5 * 0.85
        st = st * (1 - life + life * g)[..., None] * (1 - life + life * lum)
        m = np.float32(tr)
        st = st * (1 - m) + (wood_colour * g[..., None] * lum) * m
        y = y0 + (h - k) // 2
        o[y : y + k] = np.clip(st, 0, 255).astype(np.uint8)
    if life > 0.02:
        for x in (0.14, 0.38, 0.62, 0.86):
            X = int(x * W)
            b = max(2, int(W * 0.0022))
            o[:, X - b : X + b] = (o[:, X - b : X + b] * (1 - 0.8 * life) + np.array(cords) * 0.8 * life).astype(np.uint8)
            o[:, X + b : X + 2 * b] = (o[:, X + b : X + 2 * b] * (1 - 0.4 * life)).astype(np.uint8)
    return o


def weave(A, B, e, nx=16, ny=9):
    """B weaves itself over A: nx vertical and ny horizontal ribbons that pass over and under, then pull taut into a smooth image.

    Each ribbon already carries its part of B in place: nothing of the picture travels, only the ribbons' ends.
    """
    if e <= 0:
        return A
    soft = easing.smootherstep
    H, W = A.shape[:2]
    o = A.astype(np.float32)
    X = np.arange(W)
    Y = np.arange(H)
    i = X * nx // W
    j = Y * ny // H
    relief = 1 - soft((e - 0.80) / 0.20)
    ev = np.array([1 - soft((e - 0.22 * abs(k - (nx - 1) / 2) / nx * 2) / 0.52) for k in range(nx)])
    eh = np.array([1 - soft((e - 0.16 - 0.20 * k / ny) / 0.50) for k in range(ny)])
    tv, th = (1 - ev[i]) * H * 1.02, (1 - eh[j]) * W * 1.02
    yv = np.where(i[None] % 2 == 0, Y[:, None], H - 1 - Y[:, None])
    xh = np.where(j[:, None] % 2 == 0, X[None], W - 1 - X[None])
    mv, mh = yv < tv[None], xh < th[:, None]
    V, G = B.astype(np.float32), B.astype(np.float32)
    so = lambda dist: np.clip(1 - dist / (0.05 * H), 0, 1) ** 1.5 * 0.5  # noqa: E731
    o *= (1 - np.maximum(so(np.where(mv, 1e4, yv - tv[None])), so(np.where(mh, 1e4, xh - th[:, None]))))[..., None]
    bx = np.abs(((X + 0.5) * nx / W) % 1 - 0.5) * 2
    by = np.abs(((Y + 0.5) * ny / H) % 1 - 0.5) * 2
    rel = lambda b, a: 1 - relief * (0.34 * b**6 + 0.16 * a**2 - 0.05)  # noqa: E731  (dark ribbon edge, bulging where it passes over)
    V = V * rel(bx[None], by[:, None])[..., None]
    G = G * rel(by[:, None], bx[None])[..., None]
    pair = (i[None] + j[:, None]) % 2 == 0
    thread_lines = 1 - relief * (0.05 * (np.sin(X * 2 * np.pi / 3)[None]))
    V *= thread_lines[..., None]
    over = np.where(pair, mv, mv & ~mh)
    o = np.where(mh[..., None], G, o)
    o = np.where(over[..., None], V, o)
    return np.clip(o + 0.5, 0, 255).astype(np.uint8)
