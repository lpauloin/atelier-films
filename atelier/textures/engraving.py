"""Relief on a flat surface: a shape carved into it or standing out of it, lit from one side.

Both work on a float BGR image `o` and a mask `c` (float32, 0..1) of the shape. ang = direction the light comes from
(radians, 0 = right, -pi/2 = top); prof = depth in pixels.
"""

import math

import cv2
import numpy as np


def shifted(c, dx, dy):
    """The mask `c` moved by (dx, dy) pixels."""
    return cv2.warpAffine(c, np.float32([[1, 0, dx], [0, 1, dy]]), (c.shape[1], c.shape[0]))


def carve(o, c, ang, prof, fond=0.52, omb=0.85, lum=0.38):
    """Carves the mask into the surface: bottom of the hollow darkened (`fond`), shadow cast by the edge facing the light (`omb`), bright rim on the opposite edge (`lum`)."""
    dx, dy = -math.cos(ang) * prof, -math.sin(ang) * prof  # the shadow falls away from the light
    om = np.clip(c - shifted(c, dx, dy), 0, 1)
    lu = np.clip(c - shifted(c, -dx, -dy), 0, 1)
    s = max(0.6, prof / 5)
    om = cv2.GaussianBlur(om, (0, 0), s)[..., None]
    lu = cv2.GaussianBlur(lu, (0, 0), s * 0.7)[..., None]
    cs = c[..., None]
    o = o * (1 - cs * (1 - fond))
    o = o * (1 - omb * om)
    return o + (255 - o) * lum * lu * cs


def emboss(o, c, ang, prof, omb=0.6, lum=0.3):
    """The opposite: the mask stands out in relief (edge of a plate, mullion): bright rim on the light side, shadow cast outside, on the opposite side."""
    dx, dy = -math.cos(ang) * prof, -math.sin(ang) * prof
    om = np.clip(shifted(c, dx, dy) - c, 0, 1)
    lu = np.clip(c - shifted(c, dx * 0.5, dy * 0.5), 0, 1)
    om = cv2.GaussianBlur(om, (0, 0), max(0.6, prof / 3))[..., None]
    lu = cv2.GaussianBlur(lu, (0, 0), max(0.6, prof / 6))[..., None]
    o = o * (1 - omb * om)
    return o + (255 - o) * lum * lu


def incise(o, c, H):
    """Carves the mask `c` into the uint8 image `o` of a frame H pixels high, under a fixed light from the top left; -> uint8.

    Bottom of the hollow darkened by half, shadow under the top-left edge, light on the bottom-right edge.
    """
    o = o.astype(np.float32)
    d = max(2, int(H * 0.010))
    omb = np.clip(c - cv2.warpAffine(c, np.float32([[1, 0, d], [0, 1, d]]), (c.shape[1], c.shape[0])), 0, 1)
    lum = np.clip(c - cv2.warpAffine(c, np.float32([[1, 0, -d], [0, 1, -d]]), (c.shape[1], c.shape[0])), 0, 1)
    omb = cv2.GaussianBlur(omb, (0, 0), H / 450)[..., None]
    lum = cv2.GaussianBlur(lum, (0, 0), H / 600)[..., None]
    cs = c[..., None]
    fond = o * 0.50
    o = o * (1 - cs) + fond * cs
    o = o * (1 - 0.80 * omb)
    o = o + (255 - o) * 0.30 * lum
    return np.clip(o, 0, 255).astype(np.uint8)
