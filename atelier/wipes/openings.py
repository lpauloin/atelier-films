"""An opening grows in the middle of the image and shows the next one: a ringed circle, an eye, an arch, a flower cut in paper."""

import functools
import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import effects
from atelier.core.engine import smooth, ease_out
from atelier.core.photos import paste


def iris(A, B, e, ring=effects.YELLOW):
    """A circle opens in the middle, ringed with the colour `ring` (BGR)."""
    H, W = A.shape[:2]
    r = int(smooth(e) * math.hypot(W, H) * 0.53)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (W // 2, H // 2), r, 255, -1, cv2.LINE_AA)
    o = paste(A.copy(), B, m, 0, 0)
    if 0 < e < 1:
        cv2.circle(o, (W // 2, H // 2), r, ring, max(2, int(H * 0.014)), cv2.LINE_AA)
    return o


def eye(A, B, e, rim=(124, 48, 22), white=(238, 244, 244), blue=(220, 180, 86), pupil=(30, 20, 16), glint=None):
    """A round eye (a blue-glass amulet) grows in the middle of A; its pupil opens on B.

    rim, white, blue, pupil: its colours from the outside in (BGR). glint(o, x, y, rx, ry) draws the highlight on the glass.
    """
    H, W = A.shape[:2]
    x, y = W / 2, H / 2
    R = H * 0.30 * ease_out(e / 0.38, 3) if e < 0.42 else H * 0.30 * math.exp((e - 0.42) / 0.58 * math.log(19.0))
    o = A.copy()
    if R < 2:
        return o
    sh = np.zeros((H, W), np.uint8)
    if R < H:
        cv2.circle(sh, (int(x + R * 0.04), int(y + R * 0.07)), int(R * 1.03), 255, -1, cv2.LINE_AA)
        o = (o * (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), H * 0.012)[..., None].astype(np.float32) / 255)).astype(np.uint8)
    for rr, c in ((1.0, rim), (0.62, white), (0.42, blue)):
        cv2.circle(o, (int(x), int(y)), int(min(R * rr, 3 * W)), c, -1, cv2.LINE_AA)
    if R < H * 1.5 and glint:
        glint(o, x - R * 0.46, y - R * 0.56, R * 0.24, R * 0.10)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(x), int(y)), int(min(R * 0.20, 3 * W)), 255, -1, cv2.LINE_AA)
    if e < 0.42:
        cv2.circle(o, (int(x), int(y)), int(R * 0.20), pupil, -1, cv2.LINE_AA)
        return o
    k = smooth((e - 0.42) / 0.10)
    mm = (m.astype(np.float32) / 255)[..., None]
    return (o * (1 - mm) + (B * k + np.array(pupil, np.float32) * (1 - k)) * mm).astype(np.uint8)


def arch(A, B, e, shape, rule=None):
    """An arch-shaped vignette holding B grows from the middle until it fills the screen.

    shape(w, h) -> (mask uint8 h x w, outline as points) draws the arch; rule(o, mask float 0..1) -> o lays the rule that
    borders it (gold, ink…), nothing when None.
    """
    H, W = A.shape[:2]
    k = smooth(e) ** 1.6
    h = int(H * (0.30 + 3.3 * k))
    w = int(h * 0.60)
    m, c = shape(w, h)
    cx, cy = W * (0.5), H * (0.52 + 0.9 * k)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    M = np.zeros((H, W), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb > xa and yb > ya:
        M[ya:yb, xa:xb] = m[ya - y0 : yb - y0, xa - x0 : xb - x0]
    f = (M.astype(np.float32) / 255 * min(1.0, e * 6))[..., None]
    o = (A * (1 - f) + B * f).astype(np.uint8)
    if e < 0.97 and rule:
        line = np.zeros((H, W), np.float32)
        cv2.polylines(line, [np.int32(c + (x0, y0))], False, 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        cv2.line(line, (x0, y0 + h), (x0 + w, y0 + h), 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        o = rule(o, line * min(1.0, e * 6))
    return o


@functools.lru_cache(2)
def flower(W, H, n=8):
    """Distance field of a flower with n petals centred in the frame: a threshold r on it cuts a flower of radius about r (in frame heights)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (x - W / 2) / H
    y = (y - H / 2) / H
    return (np.hypot(x, y) / (0.80 + 0.20 * np.abs(np.cos(n * (np.arctan2(y, x) + 0.2) / 2)) ** 0.7)).astype(np.float32)


def flower_hole(A, B, e, papers=((189, 187, 108), (55, 164, 240), (214, 236, 247))):
    """A flower-shaped hole opens in the page A, through thicknesses of coloured paper (`papers`, BGR, from the deepest up); each layer casts a shadow on the next. B is underneath."""
    if e <= 0.001:
        return A
    H, W = A.shape[:2]
    f = flower(W, H)
    o = B.astype(np.float32)
    px = 1.6 / H
    R = 1.42
    n = len(papers)
    for i, c in enumerate((*papers, None)):
        r = easing.smootherstep(e * 1.28 - 0.07 * (n - i)) * R
        m = np.clip((f - r) / px + 0.5, 0, 1)
        s = np.clip(1 - (r - f) / 0.045, 0, 1) * (f < r) * 0.5
        o = o * (1 - s[..., None])
        C = A if c is None else np.float32(c)[None, None] * (1.0 - 0.10 * np.clip((f - r) / 0.1, 0, 1))[..., None]
        o = o * (1 - m[..., None]) + C * m[..., None]
    return np.clip(o, 0, 255).astype(np.uint8)
