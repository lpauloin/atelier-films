"""Transitions made by the camera itself: a whip pan with motion blur, a zoom through the image, a spin, a glare of sun."""

import math

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import smooth, ease_out


def whip(A, B, e, vertical=False, sign=1):
    """Whip of the camera with motion blur: A leaves and B follows it in, sideways or (vertical=True) up and down; sign = -1: the other way."""
    H, W = A.shape[:2]
    x = 0.5 - 0.5 * math.cos(math.pi * e)
    x = x**1.15
    v = math.sin(math.pi * e)
    n = H if vertical else W
    k = int(round(x * n))
    A, B = engine.motion_blur(A, v * n * 0.05, vertical), engine.motion_blur(B, v * n * 0.05, vertical)
    o = np.empty_like(A)
    if vertical:
        if sign > 0:
            o[: H - k], o[H - k :] = A[k:], B[:k]
        else:
            o[k:], o[:k] = A[: H - k], B[H - k :]
    else:
        if sign > 0:
            o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
        else:
            o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
    return o


def zoom_through(A, B, e):
    """The camera goes through A, which dissolves into B arriving from slightly too close."""
    x = smooth(e)
    return cv2.addWeighted(
        engine.zoomed(A, 1 + 0.55 * x**1.6), 1 - smooth((e - 0.25) / 0.5), engine.zoomed(B, 1.18 - 0.18 * ease_out(e, 3)), smooth((e - 0.25) / 0.5), 0
    )


def sun_glare(A, B, e, colour=(90, 175, 255)):
    """A dissolve under a warm, soft glare that crosses the frame."""
    o = cv2.addWeighted(A, 1 - smooth(e), B, smooth(e), 0)
    return engine.glow(o, 0.15 + 0.7 * e, 0.25, 0.75 * math.sin(math.pi * e), colour, 1.0)


def spin(A, B, e, turn=150, push=1.6):
    """Spin of the wheel: A leaves turning and zooming in, B arrives finishing the turn; blurred at the cut.

    turn = degrees turned by each image at the cut (half of it, eased); push = extra zoom at the cut.
    """
    H, W = A.shape[:2]
    x = smooth(e)
    if e < 0.5:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), -turn * (x * 2) ** 2 * 0.5, 1 + push * x * 2 * x * 2)
        o = cv2.warpAffine(A, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        y = (1 - x) * 2
        M = cv2.getRotationMatrix2D((W / 2, H / 2), turn * y**2 * 0.5, 1 + push * y * y)
        o = cv2.warpAffine(B, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = 1 - abs(2 * e - 1)
    return cv2.GaussianBlur(o, (0, 0), 1 + f * H / 90) if f > 0.05 else o
