"""Smoke transition: a cloud comes towards the camera, takes the whole screen, then opens on the next image.

    smoke(A, B, e, colour=…, seed=…, origin=…)    the frame at progress e; pale for steam or gas, dark for ash or dust

The cloud grows as it advances (four sheets follow one another), closes in by billows and not in one block, and takes
the light of the first image, then that of the second: the two images are never seen one over the other. It comes
from `origin` (the crater, the chimney) and withdraws by opening from the centre.
"""

import cv2
import numpy as np

_BILLOWS = {}


def _billows(g, n=1024):
    """(density, relief) of a tile of billows that repeats without a seam and has no favoured direction; g: its number"""
    if g not in _BILLOWS:
        r = np.random.default_rng(g)
        a = np.zeros((n, n), np.float32)
        for c, k in ((3, 1.0), (6, 0.75), (12, 0.55), (24, 0.38), (48, 0.24), (96, 0.14), (192, 0.08)):
            fy = np.fft.fftfreq(n, 1 / n)[:, None]
            fx = np.fft.rfftfreq(n, 1 / n)[None]
            q = np.fft.irfft2(np.fft.rfft2(r.standard_normal((n, n))) * np.exp(-(((np.hypot(fx, fy) - c * 0.55) / (c * 0.22)) ** 2)), s=(n, n))
            q = np.clip(0.5 + 0.27 * q / q.std(), 0, 1).astype(np.float32)
            a += k * (1 - np.abs(2 * q - 1))
        a = (a - np.percentile(a, 2)) / (np.percentile(a, 98) - np.percentile(a, 2))
        relief = 0.0
        for sigma, gain in ((9.0, 70.0), (22.0, 190.0)):
            gx, gy = (q_[n : 2 * n, n : 2 * n] for q_ in np.gradient(cv2.GaussianBlur(np.tile(a, (3, 3)), (0, 0), sigma)))
            relief = relief + 0.5 * np.clip(0.5 - (gx * 0.7 + gy * 0.7) * gain, 0, 1)
        relief = cv2.GaussianBlur(np.tile(relief, (3, 3)), (0, 0), 2.5)[n : 2 * n, n : 2 * n]
        _BILLOWS[g] = (np.clip(a, 0, 1), relief.astype(np.float32))
    return _BILLOWS[g]


def _step(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u**2 * (3 - 2 * u)


def smoke(A, B, e, colour=(222, 224, 228), seed=5, origin=(-0.05, 0.0), density=1.0):
    """The frame at progress e (0 -> 1) between images A and B.

    colour (BGR) of the cloud; seed: another number, other billows; origin: where it comes from, (x, y) from the centre
    of the frame, in half widths (y down); density: below 1, the images stay visible through it."""
    S = _step
    H, W = A.shape[:2]
    h, w = H // 2, W // 2
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-H / W, H / W, h))
    X, Y = X.astype(np.float32), Y.astype(np.float32)
    t = e
    al = np.zeros((h, w), np.float32)
    om = np.zeros((h, w), np.float32)
    ox, oy = origin
    for k in range(4):  # four sheets that advance one after the other towards the camera
        ph = (t * 1.35 + k / 4.0) % 1.0
        z = 0.28 + 1.5 * (1 - ph) ** 1.6
        a, relief = _billows(seed + k)
        px, py = ((X - ox * (1 - t)) * z * 330 + 512 + 97 * k + 60 * t) % 1024, ((Y - oy * (1 - t)) * z * 330 + 300 + 53 * k - 90 * t) % 1024
        v = cv2.remap(a, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        rl = cv2.remap(relief, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        f = np.sin(np.pi * ph) ** 0.8
        al += f * v
        om += f * v * rl
    om = om / np.maximum(al, 1e-3)
    al = al / 2.1
    d = np.hypot(X - ox, (Y - oy) * 1.1)
    rising = 1.28 * np.clip(t / 0.47, 0, 1) ** 0.72 - 0.55 * d * (1 - S(t, 0.12, 0.44))
    falling = 1.28 * np.clip((1 - t) / 0.47, 0, 1) ** 1.15 - 0.62 * (1.25 - np.hypot(X, Y * 1.3)) * S(t, 0.52, 0.9)
    level = np.minimum(rising, falling)  # it comes from its origin, it withdraws by opening from the centre
    m = np.clip((al * 0.85 + level * 1.25 - 0.92) * (1.9 - 0.75 * float(t < 0.5)), 0, 1) * np.clip(level * 3, 0, 1)
    m = np.maximum(m, S(t, 0.30, 0.485) * (1 - S(t, 0.515, 0.70)))
    m = cv2.resize(m**1.15 * min(1.0, density), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    om = cv2.resize(om, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    ma, mb = (cv2.resize(q, (8, 5), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1, 3) for q in (A, B))
    k = float(S(np.float32(t), 0.30, 0.70))
    light = lambda q: np.percentile(q, 70, axis=0)
    am = light(ma) * (1 - k) + light(mb) * k
    c0 = np.float32(colour)
    F = (c0 * (0.50 + 0.42 * am.mean() / 160.0) * 0.78 + am * 0.22) * (0.80 + 0.34 * om)
    ahead = cv2.resize(
        cv2.GaussianBlur(cv2.resize(B, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 5.5), (W, H), interpolation=cv2.INTER_CUBIC
    )
    kl = float(S(np.float32(t), 0.42, 0.74)) * 0.62
    F = F * (1 - kl) + (ahead * (0.70 + 0.75 * om)) * kl  # the light of the next image already comes through the cloud
    behind = cv2.resize(
        cv2.GaussianBlur(cv2.resize(A, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 7.0), (W, H), interpolation=cv2.INTER_CUBIC
    )
    ka = (1 - float(S(np.float32(t), 0.15, 0.5))) * 0.30
    F = F * (1 - ka) + behind * 1.25 * ka
    I = (A if t < 0.5 else B).astype(np.float32)
    return np.clip(I * (1 - m) + F * m, 0, 255).astype(np.uint8)


def ash(A, B, e):
    """`smoke` in the dark grey of volcanic ash or dust, rising from the bottom of the frame."""
    return smoke(A, B, e, (96, 100, 108), 40, (0.0, 0.35))
