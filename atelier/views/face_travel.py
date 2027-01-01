"""A group photo travelled face by face: the camera passes along the faces, then pulls back and stops on the whole photo.

    FaceTravel(name, zoom, part, direction, entry)    the view

The faces and the people come from the photo index (`faces`, `people`: boxes x, y, w, h in fractions of the photo). The
travelling is wide enough to hold every head and body, from the tallest person to those crouching, and never leaves
the photo.
"""

import math

import cv2
import numpy as np

from atelier.core import photos
from atelier.core.engine import smooth


class FaceTravel:
    """zoom = share of the width of the photo seen during the travelling; part = share of the shot spent travelling;
    direction: 1 = from left to right, -1 the other way; entry = share of the shot spent coming from the whole photo to the first face."""

    def __init__(s, n, zoom=0.5, part=0.48, direction=1, entry=0.0):
        s.n, s.z, s.part, s.direction, s.entry = n, zoom, part, direction, entry

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        V = photos.IDX.get(s.n, {}).get("faces") or [[0.2, 0.45, 0.05, 0.05], [0.8, 0.45, 0.05, 0.05]]
        G = photos.IDX.get(s.n, {}).get("people") or V
        y0 = min(b[1] for b in V) - 0.05
        y1 = max(b[1] + b[3] for b in G)
        r = W / H
        a = photos.photo(s.n, min(4896, int(W / s.z * 1.02)))
        h, w = a.shape[:2]
        z = max(s.z, min(1.0, (y1 - y0 + 0.04) * h * r / w))  # wide enough for every head and body
        xa = min(b[0] + b[2] / 2 for b in V)
        xb = max(b[0] + b[2] / 2 for b in V)
        xa, xb = max(xa, z / 2), min(xb, 1 - z / 2)
        yc = (y0 + y1) / 2
        u = min(1.0, t / d)
        Sf = max(W / w, H / h)
        Sz = W / (w * z)
        p = min(1.0, max(0.0, (u - s.entry) / max(0.01, s.part - s.entry)))
        p = 0.15 * p + 0.85 * smooth(p)
        q = max(smooth((u - s.part) / 0.17), 1 - smooth(u / s.entry) if s.entry else 0.0)
        xx = (xa + (xb - xa) * (p if s.direction > 0 else 1 - p)) if xb > xa else 0.5
        S = math.exp(math.log(Sz) * (1 - q) + math.log(Sf * (1.012 - 0.01 * u)) * q)
        cx = xx * (1 - q) + 0.5 * q
        cy = yc * (1 - q) + 0.5 * q
        tx = np.clip(W / 2 - cx * w * S, W - w * S, 0)
        ty = np.clip(H / 2 - cy * h * S, H - h * S, 0)
        return cv2.warpAffine(
            a, np.float32([[S, 0, tx], [0, S, ty]]), (W, H), flags=cv2.INTER_AREA if S < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
