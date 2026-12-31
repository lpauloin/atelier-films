"""A shock that shakes the whole frame: any view can be shaken on given beats (the stroke of a bell, a door slamming)."""

import math

import cv2

from atelier.compose import easing
from atelier.views import staging


def shake(o, t, strength=0.022):
    """The frame `o`, t seconds after a shock of strength `strength` (fraction of the width): it shakes as one block (shift, small turn, small zoom) and calms down in about a second; no distortion."""
    H, W = o.shape[:2]
    if t <= 0 or t > 1.1:
        return o
    dx, dy, an = (
        strength * W * easing.damped_wobble(t, 9, 4.2),
        strength * 0.8 * H * easing.damped_wobble(t + 0.02, 11.5, 4.6),
        1.1 * easing.damped_wobble(t, 7.5, 4.4),
    )
    M = cv2.getRotationMatrix2D((W / 2, H / 2), an, 1 + strength * 2.4 * math.exp(-4 * t))
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(o, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Shaken(staging.Staging):
    """any view, whose frame shakes on the given beats (stroke of a bell)"""

    def __init__(s, view, step, strokes, strength=0.022):
        s.v, s.step, s.co, s.f = view, step, strokes, strength
        s.ns = getattr(view, "ns", [getattr(view, "n", "")])

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        b = s.beat(t)
        c = [x for x in s.co if x <= b]
        return shake(o, (b - c[-1]) * s.step + 0.01, s.f) if c else o
