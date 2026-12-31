"""The screen is a grid of small pieces that turn from one image to the other: wall tiles that flip, studded bricks that build up."""

import functools
import math

import cv2
import numpy as np


def tile_flip(A, B, e, tiles, grout=(144, 171, 183), cols=8):
    """Square tiles flip over one by one, diagonally: A leaves tile by tile, the whole screen becomes a tiled wall, then each tile flips to B.

    tiles(S) -> the two alternating tile faces, S pixels square; grout = colour (BGR) seen between the flipping tiles.
    """
    H, W = A.shape[:2]
    S = W // cols
    rows = int(math.ceil(H / S))
    o = np.empty_like(A)
    o[:] = grout
    T = tiles(S)
    rg = np.random.default_rng(2).random((rows, cols))
    for j in range(rows):
        for i in range(cols):
            dl = i / cols * 0.66 + j / rows * 0.26 + rg[j, i] * 0.08
            p1 = min(1.0, max(0.0, (e - dl * 0.30) / 0.20))
            p2 = min(1.0, max(0.0, (e - 0.50 - dl * 0.30) / 0.20))
            y0, x0 = j * S, i * S
            hh = min(S, H - y0)
            tile = T[(i + j) % 2][:hh]
            if p2 > 0:
                face, kk = (tile, math.cos(p2 * math.pi)) if p2 < 0.5 else (B[y0 : y0 + hh, x0 : x0 + S], -math.cos(p2 * math.pi))
            else:
                face, kk = (A[y0 : y0 + hh, x0 : x0 + S], math.cos(p1 * math.pi)) if p1 < 0.5 else (tile, -math.cos(p1 * math.pi))
            w = max(1, int(S * kk))
            if w >= S - 1:
                o[y0 : y0 + hh, x0 : x0 + S] = face
            else:
                f2 = cv2.convertScaleAbs(cv2.resize(face, (w, hh), interpolation=cv2.INTER_AREA), alpha=0.62 + 0.38 * kk)
                o[y0 : y0 + hh, x0 + (S - w) // 2 : x0 + (S - w) // 2 + w] = f2
    return o


@functools.lru_cache(2)
def stud_relief(e):
    """Lighting of a studded piece e pixels wide: a multiplicative factor (lit edges, round stud with its shadow)."""
    r = 4
    y, x = np.mgrid[0 : e * r, 0 : e * r].astype(np.float32) / (e * r)
    q = np.ones_like(x)
    b = 0.06
    q[y < b] = 1.28
    q[x < b] = 1.14
    q[y > 1 - b] = 0.7
    q[x > 1 - b] = 0.8
    X, Y = x - 0.5, y - 0.5
    d = np.hypot(X, Y)
    om = np.hypot(X - 0.05, Y - 0.07)
    q[(om < 0.33) & (d > 0.3)] = 0.74
    q[d < 0.3] = 1.05
    ring = (d < 0.3) & (d > 0.25)
    q[ring] = (1.05 - 0.55 * (X + Y) / 0.3)[ring]
    return cv2.resize(q, (e, e), interpolation=cv2.INTER_AREA)


def studs(Aa, B, e, nx=48, direction=(1.0, 0.35)):
    """Wave of studded pieces: A builds itself in bricks of its own colours, which turn to those of B and then become B.

    nx = pieces across the frame; direction = direction of the wave (x, y).
    """
    H, W = Aa.shape[:2]
    c = math.ceil(W / nx)
    ny = math.ceil(H / c)

    def g(I):
        """the image as one flat colour per piece"""
        return cv2.resize(
            cv2.resize(cv2.copyMakeBorder(I, 0, ny * c - H, 0, nx * c - W, cv2.BORDER_REPLICATE), (nx, ny), interpolation=cv2.INTER_AREA),
            (nx * c, ny * c),
            interpolation=cv2.INTER_NEAREST,
        )[:H, :W]

    j, i = np.mgrid[0:ny, 0:nx].astype(np.float32)
    v = (i / nx * direction[0] + j / ny * direction[1]) / (abs(direction[0]) + abs(direction[1]))
    v = v - v.min()
    r = np.random.default_rng(5).random((ny, nx)).astype(np.float32) * 0.05
    k = (e * 1.62 - v - r) / 0.55
    f = lambda x: np.clip(x, 0, 1)  # noqa: E731
    up = lambda m: cv2.resize(m.astype(np.float32), (nx * c, ny * c), interpolation=cv2.INTER_NEAREST)[:H, :W, None]  # noqa: E731
    ma, mb = up(f(k / 0.3)), up(f((k - 0.7) / 0.3))
    mc = up(f((k - 0.3) / 0.4))
    mc = mc * mc * (3 - 2 * mc)
    rel = np.tile(stud_relief(c), (ny, nx))[:H, :W, None]
    q = (g(Aa) * (1 - mc) + g(B) * mc) * rel
    o = Aa * (1 - ma) + q * ma
    o = o * (1 - mb) + B * mb
    return np.clip(o, 0, 255).astype(np.uint8)
