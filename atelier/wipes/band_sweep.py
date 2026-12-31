"""A band crosses the screen and leaves the new image behind it: a frieze, a strip of cloth, a carpet unrolling, flat colours, brushstrokes."""

import cv2
import numpy as np

from atelier.core import effects
from atelier.core.engine import smooth
from atelier.core.photos import paste


def _band_at(A, B, p, strip):
    """A, with B on the left of column p and the vertical `strip` laid from p on."""
    W = A.shape[1]
    bw = strip.shape[1]
    o = A.copy()
    c = max(0, min(W, p))
    o[:, :c] = B[:, :c]
    x0, x1 = max(0, p), min(W, p + bw)
    if x1 > x0:
        o[:, x0:x1] = strip[:, x0 - p : x1 - p]
    return o


def frieze(A, B, e, strip, width=0.075):
    """A frieze crosses the screen from left to right and leaves B behind it; it ends fully out of the frame.

    strip(H, bw) -> the vertical band, H x bw pixels; width = its width as a fraction of the HEIGHT of the frame.
    """
    H, W = A.shape[:2]
    bw = int(H * width)
    return _band_at(A, B, int(-bw + (W + 2 * bw) * smooth(e)), strip(H, bw))


def cloth_band(A, B, e, strip, reverse=False, width=0.07):
    """A panel of cloth crosses the screen and uncovers B; reverse=True: from right to left.

    strip(H, bw) -> the vertical band, H x bw pixels; width = its width as a fraction of the WIDTH of the frame.
    """
    H, W = A.shape[:2]
    bw = int(W * width)
    k = int(smooth(e) * (W + bw)) - bw
    f = strip(H, bw)
    if not reverse:
        return _band_at(A, B, k, f)
    o = A.copy()
    k2 = W - k - bw
    if k2 + bw < W:
        o[:, max(0, k2 + bw) :] = B[:, max(0, k2 + bw) :]
    a0, a1 = max(0, k2), min(W, k2 + bw)
    if a1 > a0:
        o[:, a0:a1] = f[:, a0 - k2 : a1 - k2]
    return o


def carpet_roll(A, B, e, strip, width=0.15):
    """A carpet unrolls across the screen: the roll (a shaded cylinder) moves forward, casting a shadow on B behind it.

    strip(H, bw) -> the pattern seen on the roll, H x bw pixels; width as a fraction of the width of the frame.
    """
    H, W = A.shape[:2]
    bw = int(W * width)
    K = strip(H, bw)
    x = int(-bw + (W + bw) * smooth(e))
    xs = np.linspace(-1, 1, bw, dtype=np.float32)
    cyl = (0.45 + 0.65 * np.sqrt(np.clip(1 - xs * xs, 0, 1)))[None, :, None]
    o = _band_at(A, B, x, np.clip(K * cyl, 0, 255).astype(np.uint8))
    s0, s1 = max(0, x - bw // 3), max(0, min(W, x))
    if s1 > s0:
        g = (
            np.linspace(1.0, 0.55, s1 - s0, dtype=np.float32)[None, :, None]
            if s0 > 0
            else np.linspace(1.0, 0.55, bw // 3, dtype=np.float32)[None, -(s1 - s0) :, None]
        )
        o[:, s0:s1] = (o[:, s0:s1] * g).astype(np.uint8)
    return o


def colour_bands(A, B, e, colours=(effects.YELLOW, effects.BLUE, effects.RED)):
    """Three flat bands of `colours` (BGR) cross the screen at an angle and leave B behind them."""
    H, W = A.shape[:2]
    bw = W * 0.14
    X = np.arange(W, dtype=np.float32)[None] + np.arange(H, dtype=np.float32)[:, None] * 0.32
    p = -H * 0.32 + (W + H * 0.32 + 3 * bw) * smooth(e)
    o = A.copy()
    o[X < p - 3 * bw] = B[X < p - 3 * bw]
    for i, c in enumerate(colours):
        o[(X >= p - (3 - i) * bw) & (X < p - (2 - i) * bw)] = c
    return o


def ragged_edge(H, seed=3):
    """The uneven edge left by a wide brush: H values around 0..1.2, slow waves plus fine bristle marks."""
    r = np.random.default_rng(seed)
    x = np.interp(np.arange(H), np.linspace(0, H, 26), r.uniform(0, 1, 26))
    return (
        cv2.GaussianBlur(x.astype(np.float32)[:, None], (1, 61), 14)[:, 0]
        + cv2.GaussianBlur(r.uniform(0, 0.22, H).astype(np.float32)[:, None], (1, 7), 0)[:, 0]
    )


def brush(A, B, e, coat, colours):
    """A big brushstroke of several `colours` crosses the screen, each with its ragged edge, and leaves B.

    coat(W, H, colour, seed) -> the frame painted flat in that colour (with the grain of the paint).
    """
    H, W = A.shape[:2]
    X = np.arange(W)[None].astype(np.float32)
    o = A.copy()
    f = (smooth(e) * 1.62 - 0.1) * W
    for i, c in enumerate((*colours, None)):
        l = (f - i * 0.15 * W + ragged_edge(H, 3 + i) * 0.10 * W)[:, None]  # noqa: E741
        m = (np.clip((l - X) / 3, 0, 1) * 255).astype(np.uint8)
        paste(o, B if c is None else coat(W, H, c, 11 + i), m, 0, 0)
    return o
