"""Skin tones: flash photos and over-eager enhancement turn faces pink or orange. Only the colour changes, nothing is distorted."""

import cv2
import numpy as np

from atelier.image import enhance


def evening(a, strength=1.0):
    """Evening flash photos: pink or magenta skin is brought back towards a flesh tone (less red, a little yellow), the blue shadows are warmed, the whole is slightly desaturated."""
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    w = np.clip((A - 7) / 9, 0, 1) * np.clip((46 - A) / 10, 0, 1) * np.clip((L - 60) / 40, 0, 1) * np.clip((A * 1.25 - B) / 8, 0, 1) * strength
    w = cv2.GaussianBlur(w, (0, 0), max(1.0, a.shape[0] / 500))
    B2 = B + w * np.clip(A * 1.02 - B, 0, 26) * 0.78
    A2 = A * (1 - 0.30 * w)
    B2 = B2 + 3.5 * strength * np.clip((150 - L) / 110, 0, 1)
    lab[..., 1] = A2 * 0.92 + 128
    lab[..., 2] = B2 * 0.92 + 128
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def soft(o, threshold=0.36, keep=0.35):
    """Over-saturated flesh tones are held back, like `enhance.soften_skin`, but on the true skin hue only (a red sweater is not skin) and with a smoothed map.

    threshold = saturation above which the skin is held back; keep = share of the excess that is kept.
    """
    f = o.astype(np.float32) / 255
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    sat = (r - b) / np.maximum(r, 1e-3)
    q = (g - b) / np.maximum(r - b, 1e-3)
    flesh = (
        np.clip((r - g) / 0.04, 0, 1)
        * np.clip((q - 0.22) / 0.12, 0, 1)
        * np.clip((0.80 - q) / 0.12, 0, 1)
        * np.clip((r - 0.30) / 0.1, 0, 1)
        * np.clip((0.80 - sat) / 0.15, 0, 1)
    )
    k = np.where(sat > threshold, (threshold + (sat - threshold) * keep) / np.maximum(sat, 1e-3), 1.0)
    k = 1 + (k - 1) * flesh
    k = cv2.GaussianBlur(k.astype(np.float32), (0, 0), max(o.shape[:2]) / 400)
    f = r[..., None] - (r[..., None] - f) * k[..., None]
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


def less_pink(a, k=0.65):
    """Flash photos: skin leans towards pink-magenta (blue exceeds green). On flesh tones only, blue is brought back below green, then the saturation is held back."""
    f = a.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    flesh = np.clip((r - g - 8) / 20, 0, 1) * np.clip((r - 80) / 50, 0, 1) * np.clip((g - b * 0.55) / 20, 0, 1)
    flesh = cv2.GaussianBlur(flesh, (0, 0), 2.0)
    target = g * 0.86
    f[..., 0] = b - k * flesh * np.clip(b - target, 0, None)
    return enhance.soften_skin(np.clip(f, 0, 255).astype(np.uint8), 0.30, 0.30)
