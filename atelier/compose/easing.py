"""Easing curves, 0 -> 1.

    smootherstep(x)   starts and ends at rest, with no jolt of acceleration either (6x^5 - 15x^4 + 10x^3)

The engine's `lisse` is the plain smoothstep (3x^2 - 2x^3): the two curves differ, a view written with one must
keep it.
"""


def smootherstep(x):
    """Quintic ease in and out of x clamped to [0, 1]: zero speed and zero acceleration at both ends."""
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)
