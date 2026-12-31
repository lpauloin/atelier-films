"""Covering a small unwanted mark in a picture (the watermark of an image generator): with a neighbouring patch, with the mirrored opposite side, or by inpainting."""

import cv2
import numpy as np


def with_neighbour(a, mark):
    """The picture with the round mark (x, y, r[, dx]) (fractions of its width and height; r and dx of its width) covered by the patch dx away (3 r to the left by default), feathered."""
    h, w = a.shape[:2]
    x, y, r = int(mark[0] * w), int(mark[1] * h), int(mark[2] * w)
    m = np.zeros((h, w), np.float32)
    cv2.circle(m, (x, y), r, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), r * 0.22)
    dx = int(mark[3] * w) if len(mark) > 3 else -3 * r
    m = m[..., None]
    return np.clip(a.astype(np.float32) * (1 - m) + np.roll(a, -dx, 1).astype(np.float32) * m, 0, 255).astype(np.uint8)


def with_mirror(a, marks, ground=(255, 255, 255)):
    """The picture with each round mark (x, y, r, sx) in pixels covered by its mirror image: the pixel at sx - x, for a symmetric drawing (sx = sum of two symmetric abscissas)."""
    H, W = a.shape[:2]
    a = a.copy()
    for x, y, r, sx in marks:
        f = cv2.warpAffine(a, np.float32([[-1, 0, sx], [0, 1, 0]]), (W, H), flags=cv2.INTER_CUBIC, borderValue=ground)
        m = cv2.GaussianBlur(cv2.circle(np.zeros((H, W), np.uint8), (x, y), r, 255, -1), (0, 0), 1.5).astype(np.float32)[..., None] / 255
        a = np.clip(a * (1 - m) + f * m, 0, 255).astype(np.uint8)
    return a


def inpainted(a, x, y, r, reach=7):
    """The picture with the disc of radius r at (x, y), in pixels, filled in from its surroundings (Telea inpainting)."""
    m = np.zeros(a.shape[:2], np.uint8)
    cv2.circle(m, (x, y), r, 255, -1)
    return cv2.inpaint(a, m, reach, cv2.INPAINT_TELEA)
