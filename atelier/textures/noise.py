"""Noise fields. Each generator is kept as its first user wrote it: the order of the draws and the seed define the texture.

    cells(W, H, cell, seed)      smooth noise centred on 0 (-0.5 .. 0.5): random values every `cell` pixels, joined by a bicubic
                                 filter (drawn as 32-bit floats)
    cells01(W, H, cell, seed)    the same idea between 0 and 1, drawn as 64-bit floats: ANOTHER sequence for the same seed
    fog(W, H, seed)              fractal mist, twice as wide as the frame

`photos._noise` (core) is a third generator, with its own draws. They are not interchangeable: a texture made with one
cannot be made again with another.
"""

import functools

import cv2
import numpy as np


@functools.lru_cache(4)
def fog(W, H, seed=4):
    """Fractal mist, values about 0..1, H x 2W: twice the width of the frame, so that it can drift across it."""
    r = np.random.default_rng(seed)
    w, h = 640, 360
    n = np.zeros((h, w * 2), np.float32)
    for k in range(2, 8):
        s = 2**k
        n += (
            cv2.resize(r.random((max(2, h * s // 512 + 2), max(2, w * 2 * s // 512 + 2))).astype(np.float32), (w * 2, h), interpolation=cv2.INTER_CUBIC)
            / s**0.85
        )
    n -= n.min()
    return cv2.resize(n / n.max(), (W * 2, H), interpolation=cv2.INTER_CUBIC)


def cells(W, H, cell, seed=0):
    """Smooth noise W x H, values about -0.5 .. 0.5: one random value every `cell` pixels (32-bit draws), enlarged with a bicubic filter."""
    r = np.random.default_rng(seed)
    return cv2.resize(r.random((max(2, H // cell + 2), max(2, W // cell + 2)), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5


def cells01(W, H, cell, seed=0):
    """Smooth noise W x H, values about 0 .. 1: one random value every `cell` pixels (64-bit draws), enlarged with a bicubic filter."""
    r = np.random.default_rng(seed)
    return cv2.resize(r.random((max(2, H // cell + 2), max(2, W // cell + 2))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
