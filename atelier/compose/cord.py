"""A twisted cord drawn in two dimensions along a curve: three strands, lit from the top left, with its shadow."""

import numpy as np


def draw(o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True, colour=(34, 22, 226)):
    """Draws the cord in `o` along x = xc[y] (or y = xc[x] if vertical=False), radius r in pixels, between y0 and y1; -> o.

    xc       one position per row (per column when vertical=False)
    shadow    darkness of the shadow cast beside the cord (0: none)
    colour   of the silk (BGR); the three strands and their sheen are shaded from it
    """
    q = o if vertical else o.transpose(1, 0, 2)
    H, W = q.shape[:2]
    y1 = min(H, len(xc)) if y1 is None else min(H, int(y1))
    y0 = max(0, int(y0))
    if y1 - y0 < 2:
        return o
    c = np.asarray(xc, np.float32)[y0:y1]
    m = int(r * 5) + 2
    dx = np.arange(-m, m + 1, dtype=np.float32)[None]
    ic = np.floor(c).astype(int)
    X = ic[:, None] + dx.astype(int)
    g = np.gradient(c)
    co = 1 / np.sqrt(1 + g * g)
    s = np.cumsum(1 / co)
    d = (dx - (c - ic)[:, None]) * co[:, None]
    ok = (X >= 0) & (X < W)
    Xc = np.clip(X, 0, W - 1)
    Y = np.arange(y0, y1)[:, None]
    F = q[Y, Xc].astype(np.float32)
    so = np.clip(1 - np.abs(d - r * 1.1) / (r * 3.2), 0, 1) ** 1.6 * shadow
    F *= (1 - so)[..., None]
    v = d / r
    al = np.clip((1.06 - np.abs(v)) * r, 0, 1)
    z = np.sqrt(np.clip(1 - v * v, 0, 1))
    ph = np.arcsin(np.clip(v, -1, 1))
    b = np.abs(np.cos((3 * ph - 2 * np.pi * s[:, None] / (5.0 * r)) / 2)) ** 0.8
    lum = (0.30 + 0.75 * np.clip(0.80 * z - 0.5 * v, 0, 1)) * (0.58 + 0.52 * b)
    co_ = np.float32(colour)[None, None] * lum[..., None] + 26 * (np.clip(lum - 0.82, 0, 1) * 4)[..., None]
    F = F * (1 - al[..., None]) + co_ * al[..., None]
    q[np.broadcast_to(Y, X.shape)[ok], X[ok]] = np.clip(F, 0, 255).astype(np.uint8)[ok]
    return o
