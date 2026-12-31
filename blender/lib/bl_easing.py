"""bl_easing.py: easing curves shared by the scene toolboxes.

    smootherstep(x)   0 -> 1 with zero speed and zero acceleration at both ends (x is clamped to 0..1)

Not the same curve as the smoothstep `x * x * (3 - 2 * x)` that several scenes write inline.
"""


def smootherstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)
