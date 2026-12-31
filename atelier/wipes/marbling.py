"""Marbled paper: a sheet of marbling moves across the screen, carries the first image away and leaves the second behind."""

import functools

import cv2
import numpy as np


def _noise(W, H, k, seed):
    g = np.random.default_rng(seed)
    return cv2.resize(g.random((H // k + 2, W // k + 2), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5


@functools.lru_cache(4)
def marbled(W, H, palette, toward=None, amount=0.62, grain=True):
    """A sheet of marbled paper and the ragged front it advances with; -> (sheet float32 H x W x 3, front H x W).

    palette   the colours of the veins, in order (a tuple of BGR tuples; alternate with the paper colour)
    toward    None: the sheet is desaturated towards its own grey; a BGR colour: it is pulled towards that colour;
              `amount` of the original contrast is kept
    grain     fine paper grain multiplied in
    """
    q = max(1, H // 720)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u = x / W + 0.9 * _noise(W, H, 180 * q, 1) + 0.25 * _noise(W, H, 60 * q, 2)
    v = y / H + 0.9 * _noise(W, H, 180 * q, 3) + 0.25 * _noise(W, H, 60 * q, 4)
    for i in range(3):
        u, v = u + 0.07 * np.sin(v * (14 + 6 * i) + i), v + 0.05 * np.sin(u * (11 + 5 * i) + 2 * i)
    f = (np.sin(u * 16) * np.cos(v * 13) + 1) / 2
    P = np.array(palette, np.float32)
    idx = f * (len(P) - 1)
    i0 = np.clip(idx.astype(int), 0, len(P) - 2)
    tt = (idx - i0)[..., None]
    sheet = P[i0] * (1 - tt) + P[i0 + 1] * tt
    base = sheet.mean(2, keepdims=True) if toward is None else np.array(toward, np.float32)
    sheet = base + (sheet - base) * amount
    if grain:
        sheet *= (1.0 + 0.10 * _noise(W, H, 2 * q, 8) + 0.05 * _noise(W, H, 6 * q, 9))[..., None]
    front = x / W + 0.35 * _noise(W, H, 220 * q, 5) + 0.08 * _noise(W, H, 40 * q, 6)
    return sheet, front


def marbling(A, B, e, sheet, front, trail=0.85):
    """The marbling (`sheet`, `front` from `marbled`) passes across: A leaves ahead of it, B stays behind; `trail` = where its back edge follows (0.45 = no sheet at all)."""
    a = np.clip((front - (e * 2.0 - 0.45)) / 0.05, 0, 1)[..., None]
    b = np.clip((front - (e * 2.0 - trail)) / 0.05, 0, 1)[..., None]
    return (A * a + sheet * (b - a) + B * (1 - b)).astype(np.uint8)
