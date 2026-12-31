"""The curves of a move, from 0 to 1: how a camera, a letter or a transition starts and stops.

    smooth(x)        gentle start, gentle stop (the plain smoothstep, 3x^2 - 2x^3)
    ease_out(x, k)   arrives fast, settles gently; the larger k, the faster the start
    ease_in_out(u)   a long move that starts and stops gently but keeps going in between (Slide, Pano)

`smooth` and `ease_out` clamp x to 0..1; `ease_in_out` expects u already between 0 and 1.
`atelier.compose.easing.smootherstep` is another curve: a view written with one must keep it.

Former French names, still valid: lisse (smooth), sort (ease_out), _va (ease_in_out).
"""

import math


def smooth(x):
    """Smooth step: 0 below 0, 1 above 1, gentle start and gentle stop in between."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


lisse = smooth


def ease_out(x, k=4):
    """Ease out from 0 to 1 (x clamped to 0..1); the larger k, the faster the start."""
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** k  # arrives fast, settles gently


sort = ease_out


def ease_in_out(u):
    """Position (0..1) at fraction u of a long move: 45 % steady travel, 55 % a move that starts and stops at rest."""
    return 0.45 * u + 0.55 * (u - math.sin(2 * math.pi * u) / (2 * math.pi))  # starts and stops gently


_ease_in_out = _va = ease_in_out  # the names it had inside the engine
