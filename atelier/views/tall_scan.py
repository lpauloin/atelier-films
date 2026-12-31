"""A tall photo shown at full width and travelled along its height."""

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.core import photos


class TallScan:
    """Vertical photo at full width, travelled from y0 to y1 (fractions of the hidden height: 1 = bottom, 0 = top)."""

    read_factor = 1.6
    read_max = 4896

    def __init__(s, n, y0=1.0, y1=0.0):
        s.n, s.y0, s.y1 = n, y0, y1

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = photos.photo(s.n, min(s.read_max, int(W * s.read_factor)))
        h, w = a.shape[:2]
        S = W / w * 1.002
        u = t / d
        u = 0.35 * u + 0.65 * smooth(u)
        y = s.y0 + (s.y1 - s.y0) * u
        return cv2.warpAffine(
            a, np.float32([[S, 0, 0], [0, S, -y * (S * h - H)]]), (W, H), flags=cv2.INTER_LINEAR if S > 0.6 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
        )
