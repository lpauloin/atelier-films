"""Light added to a frame: sun glow, dust in the air, bloom of the highlights, rays starting from the sun.

    glow(o, x, y, force, coul, r)      a soft sun glow centered on (x, y), fractions of the frame (`P(..., halo=...)`)
    dust(o, t, force, coul, g)         specks of light drifting in front of the lens (`P(..., grains=...)`)
    find_sun(o)                        position and strength of the brightest source of the frame
    bloom(o, force, seuil, rayon)      the halo a real lens puts around the very bright areas
    rays(o, x, y, force, t, ...)       the highlights stretched away from the sun; t makes the beams turn slowly

Every function returns the frame with the light added (screen blend: a white area stays white). Nothing here
depends on the film or on the settings: a frame in, a frame out.

Former French names, still valid: lumiere (glow), poussiere (dust), soleil_de (find_sun), eclat (bloom),
rayons (rays). `seuil` is the brightness threshold, `rayon` the radius, `coul` the colour (BGR), `long` the length.
"""

import functools
import math

import cv2
import numpy as np


@functools.lru_cache(4)
def _dust_seeds(g):
    r = np.random.default_rng(g)
    return r.uniform(0, 1, (46, 6))


def dust(o, t, force, coul=(150, 205, 255), g=3):
    """Specks of light in front of the lens: they give air and depth."""
    H, W = o.shape[:2]
    c = np.zeros((H // 6, W // 6), np.uint8)
    h, w = c.shape
    for a, b, z, v, p, q in _dust_seeds(g):
        x = (a + t * (0.006 + 0.022 * z) * (1 if v > 0.3 else -1)) % 1.1 - 0.05
        y = (b - t * (0.006 + 0.015 * z) + 0.012 * math.sin(t * (0.5 + v) + 6 * p)) % 1.1 - 0.05
        cv2.circle(
            c,
            (int(x * w * 16), int(y * h * 16)),
            int((0.0018 + 0.0065 * z**3) * h * 16 * 1.6),
            int(255 * force * (0.35 + 0.65 * q) * (0.6 + 0.4 * math.sin(t * 1.3 + 9 * q)) * (1.1 - 0.7 * z)),
            -1,
            cv2.LINE_AA,
            4,
        )
    c = cv2.GaussianBlur(c, (0, 0), max(0.6, h / 330))
    c = cv2.resize(c, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.add(o, cv2.merge([cv2.multiply(c, k / 255) for k in coul]))


poussiere = dust


def glow(o, x, y, force, coul=(70, 150, 255), r=0.75):
    """Soft sun glow (additive screen blend); x, y as fractions, r = radius."""
    H, W = o.shape[:2]
    gx = np.linspace(0, W / H, 160)[None] - x * W / H
    gy = np.linspace(0, 1, 90)[:, None] - y
    g = np.exp(-(gx**2 + gy**2) / (r * r * 0.30)) * force
    g = cv2.resize((g[..., None] * np.array(coul)).clip(0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.add(o, cv2.multiply(g, cv2.bitwise_not(o), scale=1 / 255))


lumiere = glow


def find_sun(o):
    """Position (x, y as fractions) and strength of the brightest source of the frame."""
    p = cv2.resize(o, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
    Y = cv2.GaussianBlur(p.max(2), (0, 0), 3)
    _, v, _, (x, y) = cv2.minMaxLoc(Y)
    return x / 96, y / 54, v / 255


soleil_de = find_sun


def bloom(o, force=0.5, seuil=0.72, rayon=0.035, coul=(0.72, 0.88, 1.0)):
    """Soft halo around the very bright areas, like a real lens."""
    H, W = o.shape[:2]
    p = cv2.resize(o, (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    l = p.max(2, keepdims=True)
    p = p * np.clip((l - seuil) / (1 - seuil), 0, 1) ** 1.5
    g = cv2.GaussianBlur(p, (0, 0), rayon * H / 4) * 0.6 + cv2.GaussianBlur(p, (0, 0), rayon * H / 1.3) * 0.4
    g = cv2.resize((np.clip(g * np.array(coul, np.float32) * force, 0, 1) * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.add(o, cv2.multiply(g, cv2.bitwise_not(o), scale=1 / 255))


eclat = bloom


def rays(o, x=None, y=None, force=0.7, t=0.0, seuil=0.62, long=0.55, coul=(0.62, 0.84, 1.0)):
    """Rays of light: the highlights are stretched away from the sun, then added softly. t makes them live."""
    H, W = o.shape[:2]
    if x is None:
        x, y, _ = find_sun(o)
    w, h = W // 4, H // 4
    p = cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    l = p.max(2, keepdims=True)
    p = p * np.clip((l - seuil) / (1 - seuil), 0, 1) ** 2
    gx = (np.arange(w, dtype=np.float32) / w - x) * w / h
    gy = np.arange(h, dtype=np.float32)[:, None] / h - y
    an = np.arctan2(gy, gx)
    d = np.sqrt(gx * gx + gy * gy)
    st = (0.80 + 0.20 * np.sin(an * 7 + t * 0.30 + 2 * np.sin(an * 2.3 - t * 0.2))) * (0.88 + 0.12 * np.sin(an * 17 - t * 0.4))
    p = p * st[..., None]  # uneven beams that turn slowly
    cx, cy = x * w, y * h
    for pas in (long * 0.5, long * 0.17, long * 0.06):  # 3 stretching passes = 216 smooth samples
        acc = np.zeros_like(p)
        for k in range(6):
            z = 1 + pas * k / 5
            acc += cv2.warpAffine(p, np.float32([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]]), (w, h), flags=cv2.INTER_LINEAR)
        p = acc / 6
    p = p * np.exp(-d * 1.15)[..., None]
    g = cv2.resize((np.clip(p * np.array(coul, np.float32) * force * 2.2, 0, 1) * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.add(o, cv2.multiply(g, cv2.bitwise_not(o), scale=1 / 255))


rayons = rays
