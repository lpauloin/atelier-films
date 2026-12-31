"""Dimming a finished frame over time: the closing fade to black, nightfall by firelight."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth


def closing_fade(o, t, d, seconds):
    """The frame `o`, t seconds into a shot of d seconds, fading to black during the last `seconds` (black a quarter of a second before the end)."""
    k = smooth((d - 0.5 - t + 0.25) / seconds)
    return o if k >= 1 else cv2.convertScaleAbs(o, alpha=k)


def nightfall(o, u, t, hearth=(0.5, 0.62), tint=(0.72, 0.95, 1.18), start=0.22, span=0.56):
    """The frame `o` darkening and warming to the glow of a fire, at progress u (0 -> 1) of the shot, t seconds in (the flame flickers).

    hearth = where the glow is centred (fractions of the frame); tint = the gains of the night (BGR); the fall begins at
    progress `start` and takes `span`.
    """
    H, W = o.shape[:2]
    o = o.astype(np.float32)
    k = smooth((u - start) / span)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    fire = np.clip(1.15 - np.hypot((x - W * hearth[0]) / W, (y - H * hearth[1]) / H) * 1.3, 0.0, 1.0)
    L = (1 - k) + k * (0.30 + 0.50 * fire * (1 + 0.05 * math.sin(t * 13.0) + 0.03 * math.sin(t * 29.0)))
    o = o * L[..., None] * (1 + k * (np.array(tint, np.float32) - 1))
    return np.clip(o, 0, 255).astype(np.uint8)
