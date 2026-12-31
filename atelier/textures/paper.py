"""Sheets of paper drawn once per size: aged parchment, cream paper with fibres, a white page with faint contour lines.

Every sheet is a uint8 BGR image kept in memory: copy it before drawing on it. `g` is the seed: another number, another sheet.
"""

import functools
import math

import cv2
import numpy as np

from atelier.core.photos import _noise
from atelier.textures import noise


@functools.lru_cache(4)
def aged(W, H, g=1, colour=(176, 208, 228)):
    """Old paper of the given `colour` (BGR): large stains, fine fibres, browned edges."""
    b = (
        (_noise(W, H, g, 180) - 0.5) * 0.16
        + (_noise(W, H, g + 1, 40) - 0.5) * 0.055
        + (_noise(W, H, g + 2, 6) - 0.5) * 0.05
        + (np.random.default_rng(g + 3).random((H, W)).astype(np.float32) - 0.5) * 0.035
    )
    x = np.linspace(-1, 1, W)[None]
    y = np.linspace(-1, 1, H)[:, None]
    edge = np.clip(np.maximum(np.abs(x), np.abs(y)) + (_noise(W, H, g + 4, 90) - 0.5) * 0.10, 0, 1.2)
    brown = np.clip((edge - 0.80) / 0.30, 0, 1) ** 1.6
    a = np.array(colour, np.float32)[None, None] * (1 + b[..., None] * np.array([1.5, 1.1, 0.9], np.float32))
    a *= 1 - brown[..., None] * np.array([0.62, 0.50, 0.40], np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)


@functools.lru_cache(6)
def grained(W, H, g=1, colour=(196, 226, 238)):
    """Grained paper of the given `colour` (BGR): pale clouds, fibres, slightly darker and warmer edges."""
    o = np.empty((H, W, 3), np.float32)
    o[:] = colour
    n = noise.cells(W, H, max(8, H // 5), g) * 0.07 + noise.cells(W, H, max(4, H // 28), g + 1) * 0.045 + noise.cells(W, H, 2, g + 2) * 0.035
    r = np.random.default_rng(g + 3)
    f = np.zeros((H, W), np.float32)
    for _ in range(int(260 * W * H / (1280 * 720)) if W * H < 4e6 else 700):
        x, y, a, l = r.uniform(0, W), r.uniform(0, H), r.uniform(0, math.pi), r.uniform(0.006, 0.022) * H
        cv2.line(f, (int(x), int(y)), (int(x + l * math.cos(a)), int(y + l * math.sin(a))), float(r.uniform(-0.05, 0.035)), 1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    edge = np.clip(np.minimum(np.minimum(xx, W - xx), np.minimum(yy, H - yy)) / (H * 0.16), 0, 1)
    o *= (1 + n + f)[..., None]
    o *= (0.90 + 0.10 * edge**0.7)[..., None] * np.array((0.985, 1.0, 1.0), np.float32)
    return np.clip(o, 0, 255).astype(np.uint8)


@functools.lru_cache(6)
def contoured(W, H, g=3, step=14, strength=20, colour=(248, 246, 243)):
    """A page of the given `colour` crossed by faint contour lines of an imaginary relief, like a map; step = number of lines, strength = their darkness."""
    r = np.random.default_rng(g)
    z = cv2.resize(r.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    z = cv2.GaussianBlur(z, (0, 0), W / 48)
    q = (z * step * 3) % 1
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8
    slope = np.sqrt(gx * gx + gy * gy) * step * 3 + 1e-6
    dist = np.minimum(q, 1 - q) / slope
    line = np.clip(1.3 - dist / (W / 2400), 0, 1)  # line of constant thickness
    a = np.full((H, W, 3), colour, np.float32) - line[..., None] * strength * np.array([0.8, 1.0, 1.5], np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)
