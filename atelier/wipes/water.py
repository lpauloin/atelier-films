"""Water transition: the water rises across the frame, drowns the image, then withdraws on the next one.

    waterline(A, B, e, t=0.0)    the frame at progress e; t = the time in seconds, which moves the ripples and the caustics

The surface is a real waterline, slightly tilted and rippled, with a bright meniscus and a dark band just under it.
Under water the image is refracted by moving caustics, loses its reds with depth and turns blue; the two images are
exchanged while the screen is fully under water. Bind it with the time: `wipes.bind(water.waterline, timed=True)`.
"""

import cv2
import numpy as np

from atelier.compose.easing import step_between

_CAUSTICS = {}


def _caustics(w, h):
    """Two tileable fields of bright veins, as light drawn by ripples on the bottom."""
    if (w, h) not in _CAUSTICS:
        r = np.random.default_rng(9)
        L = []
        for _ in (0, 1):
            a = np.zeros((h, w), np.float32)
            for c, k in ((9, 1.0), (18, 0.6), (40, 0.35)):
                q0 = r.random((c * 9 // 16 + 2, c + 2)).astype(np.float32)
                m_, n_ = q0.shape
                q0 = np.pad(q0, 3, mode="wrap")
                px, py = w / n_, h / m_
                q = cv2.warpAffine(q0, np.float32([[px, 0, (-3 + 0.5) * px - 0.5], [0, py, (-3 + 0.5) * py - 0.5]]), (w, h), flags=cv2.INTER_CUBIC)
                a += k * (1 - np.abs(2 * q - 1))
            a = (a - a.min()) / (a.max() - a.min())
            L.append(a)
        _CAUSTICS[(w, h)] = L
    return _CAUSTICS[(w, h)]


def waterline(A, B, e, t=0.0):
    """The water rises askew with a real waterline, drowns A, and goes down again on B; e from 0 to 1, t in seconds."""
    S = step_between
    H, W = A.shape[:2]
    k_ = float(S(np.float32(e), 0.43, 0.57))
    I = A if k_ <= 0 else B if k_ >= 1 else cv2.addWeighted(A, 1 - k_, B, k_, 0)
    level = 1.12 - 1.3 * float(S(np.float32(e), 0.0, 0.47)) if e < 0.5 else -0.18 + 1.3 * float(S(np.float32(e), 0.53, 1.0))
    w, h = W // 2, H // 2
    xs = np.linspace(0, 1, w, dtype=np.float32)
    lean = (0.10 if e < 0.5 else -0.09) * (xs - 0.5)
    li = level + lean + 0.022 * np.sin(xs * 7 + t * 5) + 0.012 * np.sin(xs * 17 - t * 7.3 + 1) + 0.006 * np.sin(xs * 41 + t * 11)
    Yq = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    dep = Yq - li[None]  # > 0: under water
    m = S(dep, -0.0012, 0.0022)
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    if m.max() <= 0:
        return I.copy()
    c1, c2 = _caustics(w, h)
    s1 = np.roll(c1, (int(t * 40) % h, int(t * 60) % w), (0, 1))
    s2 = np.roll(c2, (-int(t * 34) % h, int(t * 45) % w), (0, 1))
    c = np.minimum(s1, s2)
    gx, gy = cv2.Sobel(cv2.GaussianBlur(c, (0, 0), 6), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(c, (0, 0), 6), cv2.CV_32F, 0, 1)
    P = cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)
    Xq, Yp = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    am = w * 0.11
    P = cv2.remap(P, Xq + gx * am, Yp + gy * am - h * 0.02, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    background = float(S(np.float32(e), 0.12, 0.47)) if e < 0.5 else 1 - float(S(np.float32(e), 0.53, 0.88))
    depth = np.clip(dep, 0, 1)[..., None]
    abso = np.exp(-depth * np.float32([0.55, 0.85, 2.6]) * (1 + 1.4 * background))
    P = cv2.GaussianBlur(P, (0, 0), 1 + 7 * background)
    blue = np.float32([128, 92, 22])
    s_ = P * abso * (1 - 0.55 * background) + blue * ((1 - abso) * 0.9 + 0.55 * background * 0.8)
    s_ = s_ + (np.clip(c - 0.60, 0, 1) ** 1.4 * 330)[..., None] * np.float32([0.95, 1.0, 0.75]) * np.exp(-depth * 2.2)
    s_ = s_ * (1 - 0.35 * np.exp(-((dep / 0.012) ** 2))[..., None])
    U = cv2.resize(np.clip(s_, 0, 255), (W, H), interpolation=cv2.INTER_CUBIC)
    o = I.astype(np.float32) * (1 - m) + U * m
    line = cv2.resize(np.exp(-(((dep + 0.0015) / 0.0021) ** 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(o + line * 95 * np.float32([1.0, 1.0, 0.95]), 0, 255).astype(np.uint8)
