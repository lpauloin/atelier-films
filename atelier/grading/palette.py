"""Colours as the engine wants them: (blue, green, red) tuples of integers."""


def bgr(h):
    """Colour "#rrggbb" -> (b, g, r)."""
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def shade(c, k):
    """The colour c lightened towards white by k (0 < k <= 1) or darkened by -k (k < 0); k = 0 gives c itself."""
    return tuple(int(min(255, v + (255 - v) * k)) if k > 0 else int(v * (1 + k)) for v in c)
