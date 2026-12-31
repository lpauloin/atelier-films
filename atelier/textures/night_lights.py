"""A night sky of blurred points of light that drift past, as seen out of focus from a moving window."""

import cv2
import numpy as np

SKY = ((40, 14, 4), (96, 40, 10))  # BGR, top and bottom of the frame
LIGHTS = ((255, 150, 40), (235, 205, 60), (255, 235, 215), (150, 205, 255))  # BGR
SHARES = (0.45, 0.3, 0.17, 0.08)  # how often each colour comes


def drifting(W, H, x, seed=1, sky=SKY, lights=LIGHTS, shares=SHARES, count=42):
    """The backdrop W x H (float32 BGR): a vertical gradient `sky` crossed by `count` discs of light at three depths.

    x = distance travelled, in frame widths: the near lights pass faster than the far ones. The same seed gives the same lights.
    """
    w, h = 640, 360
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    o = np.repeat((1 - g) * np.float32(sky[0]) + g * np.float32(sky[1]), w, 1)
    r = np.random.default_rng(seed)
    for _ in range(count):
        p = r.uniform(0.12, 0.5)
        ra = int(3 + 26 * p * r.uniform(0.4, 1))
        X = ((r.random() * 1.5 - x * p) % 1.5 - 0.25) * w
        Y = r.random() * h
        c = [np.float32(v) for v in lights][r.choice(len(lights), p=list(shares))]
        y0, y1, x0, x1 = max(0, int(Y - ra - 1)), min(h, int(Y + ra + 2)), max(0, int(X - ra - 1)), min(w, int(X + ra + 2))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - X) ** 2 + (yy - Y) ** 2)
            o[y0:y1, x0:x1] += (np.clip(ra + 0.5 - d, 0, 1) * (0.10 + 0.16 * r.random()))[..., None] * c
    return cv2.resize(np.clip(o, 0, 255), (W, H), interpolation=cv2.INTER_CUBIC)
