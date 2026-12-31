"""The camera of an animated map: a path through keyframes, the zoom interpolated on a logarithmic scale.

A zoom that goes from 1 to 4 looks steady when it is multiplied by the same factor every second, not when the same
amount is added: every map of the films therefore interpolates log(zoom). Four map kinds share this module; what
differs between them (the easing, how the camera is kept on the map) are arguments.

    log_zoom(z0, z1, f)                  the zoom at fraction f between z0 and z1
    lerp(a, b, f)                        the position at fraction f (numbers or arrays)
    span(times, u)                       which pair of keys u falls between, and how far (raw, before easing)
    glide(keys, u, ease)                 the camera at u along keys = [(time, position…, zoom)]
    clamp_centre(c, zoom, map, screen)   a centre pushed back so that the screen never leaves the map
    crop(cx, cy, zoom, map_w, map_h)     the whole-pixel rectangle of the map shown at that centre and zoom

This module needs neither a film nor the engine.
"""

import math


def log_zoom(z0, z1, f):
    """The zoom at fraction f (0 -> 1) of the way from z0 to z1, on a logarithmic scale."""
    return math.exp(math.log(z0) + (math.log(z1) - math.log(z0)) * f)


def lerp(a, b, f):
    """a at f = 0, b at f = 1; numbers or arrays."""
    return a + (b - a) * f


def span(times, u):
    """-> (i, x): u lies between times[i] and times[i + 1], the fraction x of the way (below 0 before the first key, above 1 after the last)."""
    i = max(0, min(len(times) - 2, sum(1 for t in times if t <= u) - 1))
    return i, (u - times[i]) / max(1e-3, times[i + 1] - times[i])


def glide(keys, u, ease):
    """The camera at time u along keys = [(time, position…, zoom), …], sorted by time; -> (position…, zoom).

    Positions (any number of them, numbers or arrays) are interpolated linearly and the zoom logarithmically, both by
    the fraction `ease(x)`, x being how far u is between its two keys. `ease` must clamp: the camera holds on the first
    key before its time and on the last one after. At least two keys.
    """
    i, x = span([k[0] for k in keys], u)
    f = ease(x)
    a, b = keys[i], keys[i + 1]
    return (*(lerp(p, q, f) for p, q in zip(a[1:-1], b[1:-1])), log_zoom(a[-1], b[-1], f))


def clamp_centre(cx, cy, scale, map_w, map_h, W, H):
    """The centre (cx, cy), in map pixels, pushed back so that a W x H screen showing the map enlarged by `scale` stays inside it."""
    return min(max(cx, W / 2 / scale), map_w - W / 2 / scale), min(max(cy, H / 2 / scale), map_h - H / 2 / scale)


def crop(cx, cy, zoom, map_w, map_h):
    """-> (x0, y0, x1, y1), whole pixels: the part of a map_w x map_h map seen at `zoom` (1 = the whole map) around (cx, cy), kept inside the map."""
    w, h = map_w / zoom, map_h / zoom
    x0 = int(min(max(0, cx - w / 2), map_w - w))
    y0 = int(min(max(0, cy - h / 2), map_h - h))
    return x0, y0, int(x0 + w), int(y0 + h)
