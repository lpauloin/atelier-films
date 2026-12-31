"""Two frames into one: a layer laid through its mask, and the transitions from a shot to the next.

    overlay(o, fg, al)            lay fg over o through the mask al (0-255)
    transition(A, B, e, kind)     the frame of the transition A -> B at e (0..1)
    motion_blur(o, n, vert)       blur along one direction, for the whip pans
    zoomed(o, z)                  the frame enlarged around its center, for the zoom

Transitions by name: "crossfade" (dissolve), "slide" / "slide-" (whip pan left / right), "rise" / "rise-" (whip
pan up / down), "zoom" (through the frame), "sun" (sun flare); any other name, "cut" included, cuts at the
middle. A theme adds its own with `engine.EXTRA["kind"] = function(A, B, e) -> frame`: those are looked up first.
"""

import math

import cv2
import numpy as np

from atelier.core import settings
from atelier.core.lighting import glow
from atelier.core.tweens import ease_out, smooth


def overlay(o, fg, al):
    """Lay fg over o through the mask al (0-255), working only inside the box of the mask. Returns o."""
    x, y, w, h = cv2.boundingRect(al)
    if not w:
        return o
    A = cv2.merge([al[y : y + h, x : x + w]] * 3)
    r = o[y : y + h, x : x + w]
    o[y : y + h, x : x + w] = cv2.add(cv2.multiply(fg[y : y + h, x : x + w], A, scale=1 / 255), cv2.multiply(r, 255 - A, scale=1 / 255))
    return o


def motion_blur(o, n, vertical=False):
    """Blur along one direction over n pixels: horizontal, or vertical when `vertical`."""
    n = int(n) | 1
    return o if n < 3 else cv2.blur(o, (1, n) if vertical else (n, 1))


def zoomed(o, z):
    """The frame enlarged z times around its center (edges mirrored)."""
    H, W = o.shape[:2]
    return cv2.warpAffine(o, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def transition(A, B, e, kind):
    """A -> B, e from 0 to 1. kind: a key of settings.EXTRA, "crossfade", "slide", "slide-", "rise", "rise-", "zoom" or "sun"; any other name cuts at the middle."""
    H, W = A.shape[:2]
    if kind in settings.EXTRA:
        return settings.EXTRA[kind](A, B, min(1.0, max(0.0, e)))
    if kind == "crossfade":
        return cv2.addWeighted(A, 1 - smooth(e), B, smooth(e), 0)
    if kind in ("slide", "slide-", "rise", "rise-"):  # whip pan with motion blur
        x = 0.5 - 0.5 * math.cos(math.pi * e)
        x = x**1.15
        v = math.sin(math.pi * e)
        ve = kind.startswith("rise")
        s = -1 if kind.endswith("-") else 1
        n = H if ve else W
        k = int(round(x * n))
        A, B = motion_blur(A, v * n * 0.05, ve), motion_blur(B, v * n * 0.05, ve)
        o = np.empty_like(A)
        if ve:
            if s > 0:
                o[: H - k], o[H - k :] = A[k:], B[:k]
            else:
                o[k:], o[:k] = A[: H - k], B[H - k :]
        else:
            if s > 0:
                o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
            else:
                o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
        return o
    if kind == "zoom":  # we go through the frame
        x = smooth(e)
        return cv2.addWeighted(zoomed(A, 1 + 0.55 * x**1.6), 1 - smooth((e - 0.25) / 0.5), zoomed(B, 1.18 - 0.18 * ease_out(e, 3)), smooth((e - 0.25) / 0.5), 0)
    if kind == "sun":  # warm, soft glare
        o = cv2.addWeighted(A, 1 - smooth(e), B, smooth(e), 0)
        return glow(o, 0.15 + 0.7 * e, 0.25, 0.75 * math.sin(math.pi * e), (90, 175, 255), 1.0)
    return B if e >= 0.5 else A
