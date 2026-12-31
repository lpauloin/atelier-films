"""The camera travels through a grove towards a photo: stalks pass on both sides, out of focus when close, and the photo at the far end grows to full frame."""

import cv2
import numpy as np

from atelier.compose import paste
from atelier.core.photos import framing, view
from atelier.textures import noise
from atelier.views import staging


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


def _blend(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


class GroveApproach(staging.Staging):
    """the camera moves forward through a grove of tall stalks, blurred by their distance; the photo, at the far end, grows to full frame. arrival = fraction of the shot at which the photo is full frame; nb = number of stalks; seed = seed of their places"""

    haze = (34, 74, 48)  # the light between the stalks, behind the photo (BGR)
    kinds = 6  # how many different stalks `stalk` can draw
    trunk = (40, 96, 70)  # of a plain stalk

    def stalk(s, i, h, blur, dark):
        """stalk number i, h pixels high, blurred by `blur` pixels and darkened to `dark`: float sprite (h, w, 4), colour premultiplied, alpha 0..255. A plain trunk here; a look cuts its own out of a drawing."""
        w = max(2, int(h * (0.012 + 0.004 * i)))
        b = int(blur * 3)
        p = np.zeros((h, w + 2 * b, 4), np.float32)
        p[:, b : b + w] = (*s.trunk, 255)
        if blur > 0.4:
            p = cv2.GaussianBlur(p, (0, 0), blur)
        p[..., :3] *= dark
        return p

    def __init__(s, n, anchor=None, arrival=0.74, nb=26, seed=5):
        s.n, s.anchor, s.arrival, s.nb, s.g = n, anchor, arrival, nb, seed

    def image(s, t, d, W, H, under=None):
        u = min(1.0, max(0.0, (t - 0.1) / (d * s.arrival)))
        v = u * u * (3 - 2 * u) * 0.75 + u * 0.25
        r = np.random.default_rng(s.g)
        zc = v * 10.9
        a = s.read(s.n, int(max(W, H) * 1.4))
        cx, cy, _ = framing(s.n, a.shape[1] / a.shape[0])
        cx, cy = s.anchor or (cx, cy)
        im = view(a, W, H, cx, cy, 1.0)
        s.check(s.n, cx, cy, 1.0, W, H)
        f = cv2.GaussianBlur(cv2.resize(im, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 5)
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        f = f * 0.22 + np.array(s.haze, np.float32) * (0.55 + 0.75 * noise.cells01(W, 1, W // 34, 15))[..., None] * np.linspace(1.35, 0.6, H)[:, None, None]
        k = 0.56 + 0.44 * v**1.6
        M = np.float32([[k, 0, W / 2 * (1 - k)], [0, k, H / 2 * (1 - k)]])
        m = cv2.warpAffine(np.ones((H, W), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
        m = np.clip(cv2.GaussianBlur(m, (0, 0), 1 + H * 0.05 * (1 - v)) if v < 0.999 else m, 0, 1)
        o = _blend(f, cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), m)
        L = []
        for i in range(s.nb):
            z = 1.3 + 9.6 * (i + r.random() * 0.6) / s.nb
            x = r.uniform(0.10, 2.2) * (1 if i % 2 else -1) * (0.55 + 0.06 * z)
            L.append((z, x, int(r.integers(0, s.kinds)), r.random()))
        for z, x, i, q in sorted(L, reverse=True):
            dz = z - zc
            if dz < 0.35:
                continue
            e = 2.2 / dz
            X = W / 2 + x * e * W * 0.30
            h = int(min(6.5, max(1.15, e * 1.25)) * H)
            h = int(round(h / 24) * 24)
            fl = abs(1 / dz - 0.30) * H * 0.013
            fl = round(min(H * 0.035, fl) * 2) / 2
            so = round(min(1.0, 0.55 + 0.5 / max(0.5, dz) + 0.1 * q), 1)
            p = s.stalk(i, h, fl, so)
            w = p.shape[1]
            if X + w / 2 < 0 or X - w / 2 > W:
                continue
            fa = min(1.0, (dz - 0.35) / 0.5)
            p = p * fa if fa < 1 else p
            o = paste.lay_premultiplied(o, p, X, int((h - H) * (0.2 + 0.5 * q)))
        return _u8(o)
