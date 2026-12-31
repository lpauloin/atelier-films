"""Grades applied to a photo or to the finished frame (uint8 BGR in, uint8 BGR out): what gives a film its colour.

    muted(o, keep)              colours held back a little
    storm(o, k)                 dark and dramatic: restrained colours, bluish shadows, dense image, very dark edges
    cinema(o)                   contrast, cool shadows, warm highlights, darkened edges
    gentle(o, t)                a soft curve, slightly cool shadows, slightly warm highlights, light vignette
    blue_hour(a, k, warmth)      a set pushed towards the blue hour; its warm lights stay golden
    night_blue(n, L, bas)       a night photo whose yellow floodlight becomes night blue
    reds_to_hue(a, tint…)     the reds of an image moved to another hue (indigo), golds and whites untouched
    night_backdrop(n, W, H, k)  a photo blurred, graded by `storm` and dimmed: a page background in its colours

A theme chooses one as its finish (`engine.FINISH = looks.gentle`) or applies it in its views.
"""

import functools

import cv2
import numpy as np

from atelier.core.photos import photo, view  # bound at import, as the themes had them (`transitions.depth` swaps the reader of the photos module for a while)
from atelier.textures import vignette


def muted(o, keep=0.97):
    """The image with its saturation multiplied by `keep` (around the mean of the three channels)."""
    f = o.astype(np.float32) / 255
    g = f.mean(2, keepdims=True)
    f = g + (f - g) * keep
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def storm(o, k=1.0):
    """Storm sky: restrained colours, bluish shadows, dense image, very dark edges; k = strength."""
    f = o.astype(np.float32) / 255
    g = f[..., 0:1] * 0.11 + f[..., 1:2] * 0.59 + f[..., 2:3] * 0.30
    f = g + (f - g) * (1 - 0.42 * k)
    f = np.clip(f, 0, 1) ** (1 + 0.30 * k)
    f = (f - 0.40) * (1 + 0.22 * k) + 0.40
    f += (1 - g) * np.array([0.045, 0.012, -0.022], np.float32) * k
    f *= vignette.oval(o.shape[1], o.shape[0], round(0.25 + 0.50 * k, 2))
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


@functools.lru_cache(8)
def night_backdrop(n, W, H, k=0.42):
    """Page background: the photo `n` blurred, graded by `storm` and dimmed to `k`."""
    a = view(photo(n, 1400), W // 6, H // 6, 0.5, 0.45, 1.08)
    a = cv2.GaussianBlur(a, (0, 0), 5)
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
    return (storm(a, 1.0) * k).astype(np.uint8)


def cinema(o, contrast=1.10, split=(-0.030, 0.0, 0.034), edges=(0.34, 1.3)):
    """Cinema look: contrast, shadows and highlights pulled apart by `split` (BGR: cool shadows, warm highlights), edges darkened (strength, power)."""
    f = o.astype(np.float32) / 255
    l = f.mean(2, keepdims=True)
    f = f + (l - 0.5) * (f - f * f) * 0.0
    f = (f - 0.5) * contrast + 0.5
    f += (l - 0.5) * np.array(split, np.float32)
    return cv2.multiply((np.clip(f, 0, 1) * 255).astype(np.uint8), vignette.multiplier_u8(o.shape[1], o.shape[0], *edges), scale=1 / 255)


@functools.lru_cache(1)
def gentle_curve():
    """Lookup table (256, 1, 3) of `gentle`: a slight S curve, shadows a little cool, highlights a little warm."""
    x = np.arange(256, dtype=np.float32) / 255
    c = x + 0.03 * x * (1 - x) * (2 * x - 1) * 2
    r_, g_, b_ = c + 0.012 * x**2 - 0.008 * (1 - x) ** 2, c + 0.003 * (1 - x) ** 2, c - 0.012 * x**2 + 0.012 * (1 - x) ** 2
    return np.stack([np.clip(k * 255 + 0.5, 0, 255).astype(np.uint8) for k in (b_, g_, r_)], 1).reshape(256, 1, 3)


def gentle(o, t=0.0):
    """The same look for every shot: gentle curve, slightly cool shadows, slightly warm highlights, light vignette. (t: the time, unused; the signature of a finish.)"""
    H, W = o.shape[:2]
    return cv2.multiply(cv2.LUT(o, gentle_curve()), vignette.multiplier_u8(W, H, 0.15, 1.5, (160, 90)), scale=1 / 255)


def blue_hour(a, k=0.85, warmth=1.0):
    """Grades a SET (never a photo of people) towards the blue hour; the bright, warm lights stay golden, in small touches.

    k = strength of the grade; warmth = how much the warm lights are protected.
    """
    x = a.astype(np.float32) / 255
    l = x @ np.float32([0.114, 0.587, 0.299])
    t = np.array([0, 0.25, 0.5, 0.78, 1.0], np.float32)
    c = np.float32([[0.055, 0.02, 0.008], [0.40, 0.17, 0.055], [0.74, 0.43, 0.19], [0.95, 0.74, 0.52], [1.0, 0.96, 0.90]])
    q = np.stack([np.interp(l, t, c[:, i]) for i in range(3)], -1)
    w = np.clip((x[..., 2] - x[..., 0] - 0.10) / 0.35, 0, 1) * np.clip((l - 0.66) / 0.24, 0, 1) * warmth
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), a.shape[1] / 250)[..., None]
    m = k * (1 - w)
    return np.clip((x * (1 - m) + q * m) * 255, 0, 255).astype(np.uint8)


@functools.lru_cache(6)
def night_blue(n, L, bottom=0.68):
    """Night photo `n` WITH NOBODY in it (lanterns, grass), read at long side L: the yellow light of the floodlights becomes night blue.

    Bulbs and lanterns (bright spots above the height `bottom`, fraction of the photo) keep their colour.
    """
    a = photo(n, L)
    x = a.astype(np.float32) / 255
    l = x.max(2)
    w = np.clip((x[..., 2] - x[..., 0]) / np.maximum(l, 0.02) / 0.30, 0, 1) * (
        1 - np.clip((cv2.GaussianBlur(l, (0, 0), L / 700) - 0.68) / 0.18, 0, 1) * np.clip((bottom - np.linspace(0, 1, x.shape[0])[:, None]) / 0.05, 0, 1)
    )
    w = cv2.GaussianBlur(w, (0, 0), L / 900)[..., None]
    q = l[..., None] ** 1.12 * np.float32([1.02, 0.50, 0.20])
    return np.clip((x * (1 - w) + q * w) * 255, 0, 255).astype(np.uint8)


def reds_to_hue(a, tint=110, sat=1.05, val=0.92):
    """The reds of image `a` become the hue `tint` (degrees / 2, as OpenCV counts: 110 = indigo); golds and whites do not move.

    sat, val = factors on the saturation and the value of the recoloured parts.
    """
    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)
    H = h[..., 0] * 360 / 255
    d = np.minimum(np.abs(H - 354), 360 - np.abs(H - 354))
    k = np.clip((24 - d) / 8, 0, 1) * np.clip(h[..., 1] / 60, 0, 1)
    b = h.copy()
    b[..., 0] = tint * 2 * 255 / 360
    b[..., 1] = np.clip(h[..., 1] * sat, 0, 255)
    b[..., 2] = np.clip(h[..., 2] * val, 0, 255)
    b = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_HSV2BGR_FULL).astype(np.float32)
    return np.clip(a * (1 - k[..., None]) + b * k[..., None], 0, 255).astype(np.uint8)
