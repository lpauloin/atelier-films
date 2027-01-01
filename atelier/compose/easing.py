"""Easing curves, 0 -> 1.

    smootherstep(x)   starts and ends at rest, with no jolt of acceleration either (6x^5 - 15x^4 + 10x^3)
    pop(u)            a sticker appearing: grows fast, overshoots a little, settles
    between(a, b, x)  the engine's smoothstep across the interval [a, b]
    damped_bounce(x)  reaches 1 and bounces around it a little; damped_wobble(x): what is left of a shock, around 0
    smoothstep_array(x)   the plain smoothstep of an array; step_between(x, a, b): the same across [a, b]
    spring(x)         a damped spring released at 0: overshoots 1, comes back, settles (not clamped)
    rest_to_rest(x)   starts and ends at rest, almost constant speed in between: a slow camera move

Not a curve from 0 to 1 but kept with them: `beat_punch(t, step)`, a short impulse that comes back with the music.

The engine's `smooth` is the plain smoothstep (3x^2 - 2x^3): the two curves differ, a view written with one must
keep it.
"""

import math

import numpy as np

from atelier.core.engine import smooth, ease_out


def smootherstep(x):
    """Quintic ease in and out of x clamped to [0, 1]: zero speed and zero acceleration at both ends."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def pop(u):
    """Ease of something that pops up: fast growth (cubic ease-out), a small overshoot around the middle, then rest at 1."""
    u = min(1.0, max(0.0, u))
    return ease_out(u, 3) * (1 + 0.16 * math.sin(math.pi * u) * (1 - u))


def spring(x, k=6.0, w=9.0):
    """Position of a damped spring released at x = 0: 0 before, then it swings around 1 and settles (k = damping, w = angular frequency)."""
    return 0.0 if x <= 0 else 1 - math.exp(-k * x) * (math.cos(w * x) + k / w * math.sin(w * x))


def rest_to_rest(x):
    """Ease of a slow move that starts and ends at rest and is almost constant in the middle: half linear, half smootherstep."""
    x = min(1.0, max(0.0, x))
    return 0.5 * x + 0.5 * smootherstep(x) if 0 < x < 1 else x


def beat_punch(t, step, lead=0.25, beats=4, amount=0.30, decay=0.16):
    """A small impulse on the music: `amount` on the first beat of each bar of `beats` beats, dying away in about `decay` seconds.

    t = seconds into the shot (the first beat falls at `lead`), step = seconds of a beat; 0 when step is not given.
    """
    return amount * math.exp(-(((t - lead) % (step * beats)) / decay)) if step else 0.0


def between(a, b, x):
    """Smoothstep of x across the interval [a, b]: 0 before a, 1 after b."""
    return smooth((x - a) / (b - a))


def damped_bounce(x, f=2.6, a=5.5):
    """0 -> 1 with a small damped bounce: an oscillation of frequency f that dies away at rate a."""
    return 0.0 if x <= 0 else 1 - math.exp(-a * x) * math.cos(2 * math.pi * f * x)


def damped_wobble(x, f=9.0, a=5.0):
    """A wobble around 0 that dies away (0 at x <= 0): what is left of a shock, x seconds later."""
    return 0.0 if x <= 0 else math.exp(-a * x) * math.sin(2 * math.pi * f * x)


def smoothstep_array(x):
    """The plain smoothstep of an array, clipped to [0, 1]."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def step_between(x, a, b):
    """The plain smoothstep of x (a number or an array) across the interval [a, b]: 0 before a, 1 after b."""
    u = np.clip((x - a) / (b - a), 0, 1)
    return u**2 * (3 - 2 * u)
