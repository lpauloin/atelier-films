"""Drum transition: both images are fixed on a cylinder with metal hoops that turns by a quarter turn."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth


def drum(A, B, e, metal=(40, 120, 190), hoop=(45, 135, 205)):
    """The frame at progress e (0 -> 1) between images A and B; `metal` (BGR) shows between the images, `hoop` rims the top and the bottom."""
    H, W = A.shape[:2]
    u = smooth(e)
    c = math.sin(math.pi * e) ** 0.7
    th = u * math.pi * 0.56
    x = np.linspace(-1, 1, W, dtype=np.float32)
    R = 1.0 + 0.06 * c
    an = np.arcsin(np.clip(x / R, -1, 1))
    flat = x * math.pi / 4 * 1.0
    an = an * c + flat * (1 - c)
    g1, g2 = (an + th) / (math.pi / 2) + 0.5, (an + th - math.pi * 0.56) / (math.pi / 2) + 0.5
    y = np.linspace(-0.5, 0.5, H, dtype=np.float32)[:, None]
    bulge = 1 + 0.10 * c * (1 - np.sqrt(np.clip(1 - (x * 0.98) ** 2, 0, 1)))[None]
    my = ((y * bulge * (1 + 0.05 * c) + 0.5) * H).astype(np.float32)

    def read(I, g):
        return cv2.remap(I, np.repeat((g * W).astype(np.float32)[None], H, 0), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    in1, in2 = (g1 >= 0) & (g1 <= 1), (g2 >= 0) & (g2 <= 1)
    o = np.zeros((H, W, 3), np.float32)
    o[:] = np.float32(metal) * (0.55 + 0.45 * np.cos((an * 9)[None, :, None]) ** 2)
    if in1.any():
        o[:, in1] = read(A, g1)[:, in1]
    if in2.any():
        o[:, in2] = read(B, g2)[:, in2]
    o *= (1 - c * (1 - np.sqrt(np.clip(1 - (x * 0.97) ** 2, 0, 1))) * 0.85)[None, :, None]
    b = max(1, int(0.045 * H * c))
    for z in (slice(0, b), slice(H - b, H)):
        o[z] = np.float32(hoop) * (0.5 + 0.5 * np.sin(np.linspace(0, math.pi, b))[:, None, None]) * (1 - 0.5 * x**2)[None, :, None] if c > 0.02 else o[z]
    return np.clip(o, 0, 255).astype(np.uint8)
