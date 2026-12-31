"""Cuts with an accent on the beat: a white flash, a burst of colour, an image that lands slightly too close and settles."""

import math

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import ease_out


def white_flash(A, B, e, strength=0.85, push=0.05):
    """Cut in the middle, under a very short white flash and a small push in: for bursts of shots, on the strong beat."""
    k = (1 - abs(2 * e - 1)) ** 1.5 * strength
    o = A if e < 0.5 else B
    return cv2.addWeighted(engine.zoomed(o, 1 + push * (1 - abs(2 * e - 1))), 1 - k, np.full_like(o, 255), k, 0)


def colour_burst(A, B, e, colour, strength=0.92):
    """Cut in the middle, under a burst of the flat `colour` (BGR)."""
    c = np.array(colour, np.float32)
    src = A if e < 0.5 else B
    a = math.sin(math.pi * e) ** 2 * strength
    return (src * (1 - a) + c * a).astype(np.uint8)


def settle(A, B, e, closer=0.09, cut=0.35):
    """Hard cut at `cut`: the new image arrives `closer` too close (fraction of zoom) and settles; no flash."""
    if e < cut:
        return A
    return engine.zoomed(B, 1 + closer * (1 - ease_out((e - cut) / (1 - cut), 3)))
