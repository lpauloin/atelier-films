"""Painted matter: gold laid in a shape, flat colours made uneven like hand-applied pigment, gouache laid in thousands of brushstrokes (and the rays of a painted sun to paint that way)."""

import math

import cv2
import numpy as np

from atelier.textures import noise


def gild(o, m, g=4, gold=(60, 154, 195), light=(138, 213, 236)):
    """Fills the mask m (0..1) of image `o` with gold: flat golden ochre `gold`, cloudy highlights `light` and shadows, a small sparkle; -> uint8."""
    H, W = o.shape[:2]
    n = noise.cells(W, H, max(3, H // 14), g) * 0.55 + noise.cells(W, H, max(2, H // 240), g + 1) * 0.30
    c = np.array(gold, np.float32) * (1 + 0.30 * n[..., None])
    hi = np.clip((n - 0.12) / 0.2, 0, 1)[..., None] * 0.75
    c = c * (1 - hi) + np.array(light, np.float32) * hi
    m = m[..., None] if m.ndim == 2 else m
    return np.clip(o * (1 - m) + c * m, 0, 255).astype(np.uint8)


def uneven(a, g=7, strength=1.0):
    """Makes a flat-colour drawing look painted: uneven pigment (more in the dark colours), grain, slightly softened edges; -> uint8."""
    H, W = a.shape[:2]
    n = noise.cells(W, H, max(3, H // 30), g) * 0.10 + noise.cells(W, H, 2, g + 1) * 0.06
    f = cv2.GaussianBlur(a, (0, 0), 0.55).astype(np.float32)
    lum = f.mean(2, keepdims=True) / 255
    return np.clip(f * (1 + strength * n[..., None] * (1.25 - lum)), 0, 255).astype(np.uint8)


def brushstrokes(colour, field=None, size=60, seed=1, var=0.09, density=1.6):
    """Flat colours (H, W, 3) painted in gouache: thousands of brushstrokes of length about `size`, oriented by `field` (angles in radians, H x W), in slightly varied colours (`var`), `density` layers deep, with a fine grain; -> uint8. The seed defines every stroke."""
    H, W = colour.shape[:2]
    r = np.random.default_rng(seed)
    o = colour.astype(np.float32).copy()
    for k, op in ((1.0, 0.85), (0.45, 0.7)):
        L = size * k
        n = int(density * H * W / (L * L * 0.55))
        X = r.uniform(0, W, n)
        Y = r.uniform(0, H, n)
        for x, y in zip(X, Y):
            xi, yi = int(x), int(y)
            a = (field[yi, xi] if field is not None else 0) + r.normal(0, 0.22)
            c = colour[yi, xi].astype(np.float32)
            c = c * (1 + r.normal(0, var)) + r.normal(0, 5, 3)
            l = L * r.uniform(0.6, 1.5)
            e = max(2, int(L * r.uniform(0.12, 0.30)))
            dx, dy = math.cos(a) * l / 2, math.sin(a) * l / 2
            p = tuple(float(v) for v in np.clip(c, 0, 255))
            q = (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy))
            x0, x1, y0, y1 = (
                max(0, min(q[0][0], q[1][0]) - e),
                min(W, max(q[0][0], q[1][0]) + e + 1),
                max(0, min(q[0][1], q[1][1]) - e),
                min(H, max(q[0][1], q[1][1]) + e + 1),
            )
            if x1 <= x0 or y1 <= y0:
                continue
            z = o[y0:y1, x0:x1]
            t = z.copy()
            off = np.array([x0, y0])
            cv2.line(t, tuple(int(v) for v in np.array(q[0]) - off), tuple(int(v) for v in np.array(q[1]) - off), p, e, cv2.LINE_AA)
            f = op * (0.55 + 0.45 * r.random())
            o[y0:y1, x0:x1] = z * (1 - f) + t * f
    g = r.normal(0, 1, (H, W)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.1) * 7
    return np.clip(o + g[..., None], 0, 255).astype(np.uint8)


def rays(C, tones, nb):
    """A square of side C cut into `nb` rays around its centre, coloured in turn with `tones`; -> (flat colours uint8, angle of each pixel): ready for `brushstrokes`."""
    y, x = np.mgrid[0:C, 0:C].astype(np.float32) - C / 2
    a = np.arctan2(y, x)
    k = np.floor((a / (2 * np.pi) + 0.5) * nb).astype(int) % nb
    return np.array([tones[i % len(tones)] for i in range(nb)], np.uint8)[k], a
