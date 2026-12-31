"""Small ornaments drawn on a page or over a photo: rules that grow, lozenges, pen strokes, pen-drawn frames, ink.

Positions given as fractions of the frame are named cx, x, y, l; those in pixels say so. Colours are BGR and belong to
the look: every function takes them as an argument.

    lozenge(o, x, y, r, coul)                 a filled diamond, in pixels
    growing_rule(o, x, y, l, t, ep, coul)     a plain bar that grows from its left end
    ornate_rule(o, cx, y, l, t, …)            a thin centred rule with a lozenge in the middle and one at each end
    ink(o, m, coul, force)                    lays ink through a mask: the ink darkens what is under it
    pen_stroke(m, p, q, ep, g, n)             a slightly shaky pen stroke, drawn in a mask
    pen_frame(o, x0, y0, x1, y1, ep, …)       a double pen-drawn frame with lozenges at the corners
"""

import math

import cv2
import numpy as np

from atelier.core.engine import ease_out


def lozenge(o, x, y, r, colour):
    """A filled diamond of half-diagonal r centred on (x, y), in pixels; -> o."""
    cv2.fillPoly(o, [np.int32([(x, y - r), (x + r, y), (x, y + r), (x - r, y)])], colour, cv2.LINE_AA)
    return o


def growing_rule(o, x, y, l, t, ep, colour):
    """A bar from (x, y), l wide when complete and ep thick (at least 2 pixels), that grows during 0.7 s; t = seconds since it started; -> o."""
    H, W = o.shape[:2]
    e = ease_out(t / 0.7, 3)
    if e > 0:
        cv2.rectangle(o, (int(x * W), int(y * H)), (int((x + l * e) * W), int(y * H + max(2, ep * H))), colour, -1)
    return o


def ornate_rule(o, cx, y, l, t, colour, remaining=None, thickness=(2, 0.003), sizes=(0.011, 0.005)):
    """A rule centred on (cx, y), l wide when complete, that stretches out from its centre during 0.8 s; -> o.

    A lozenge sits in the middle and a smaller one at each end. remaining = seconds left before it must be gone (it shrinks
    back during the last 0.3 s; None: it stays). thickness = (least pixels, fraction of the height); sizes = half-diagonals
    of the middle and end lozenges, fractions of the height.
    """
    H, W = o.shape[:2]
    e = ease_out(t / 0.8, 3)
    if remaining is not None:
        e = e * min(1.0, max(0.0, remaining / 0.3))
    if e <= 0:
        return o
    X, Y, L = cx * W, y * H, l * W * e / 2
    cv2.line(o, (int(X - L), int(Y)), (int(X + L), int(Y)), colour, max(thickness[0], int(thickness[1] * H)), cv2.LINE_AA)
    lozenge(o, int(X), int(Y), int(sizes[0] * H), colour)
    for s in (-1, 1):
        lozenge(o, int(X + s * L), int(Y), int(sizes[1] * H), colour)
    return o


def ink(o, m, colour, strength=0.92):
    """Lays ink of colour `colour` on `o` through the mask m (0-255), in place: at `strength` 1 the ink covers entirely; -> o."""
    k = (m.astype(np.float32) * (strength / 255))[..., None]
    o[:] = (o * (1 - k) + np.array(colour, np.float32) * k).astype(np.uint8)
    return o


def pen_stroke(m, p, q, ep, g=0, n=14):
    """A pen stroke from p to q (pixels), ep thick, drawn at 255 in the mask m; slightly shaky, the same for a given seed g; -> m."""
    r = np.random.default_rng(abs(int(g)))
    t = np.linspace(0, 1, n)[:, None]
    pts = np.array(p, np.float32) * (1 - t) + np.array(q, np.float32) * t
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    pts[1:-1] += r.normal(0, min(ep * 0.55, L * 0.004 + 0.3), (n - 2, 2))
    cv2.polylines(m, [np.int32(np.round(pts * 16))], False, 255, max(1, int(round(ep))), cv2.LINE_AA, 4)
    return m


def pen_frame(o, x0, y0, x1, y1, ep, colour, g=0, corners=True, strength=0.92):
    """A double pen-drawn rule around the rectangle (x0, y0)-(x1, y1), in pixels, with lozenges at the corners (`corners`), inked on `o`; -> o."""
    H, W = o.shape[:2]
    a0, b0, a1, b1 = max(0, int(x0 - 4 * ep)), max(0, int(y0 - 4 * ep)), min(W, int(x1 + 4 * ep) + 1), min(H, int(y1 + 4 * ep) + 1)
    m = np.zeros((b1 - b0, a1 - a0), np.uint8)
    for d, e in ((0, ep), (ep * 2.6, ep * 0.45)):
        P = [(x0 - d - a0, y0 - d - b0), (x1 + d - a0, y0 - d - b0), (x1 + d - a0, y1 + d - b0), (x0 - d - a0, y1 + d - b0)]
        for i in range(4):
            pen_stroke(m, P[i], P[(i + 1) % 4], e, g + i)
    if corners:
        for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            c = ep * 3.2
            cv2.fillPoly(m, [np.int32([(cx - a0, cy - b0 - c), (cx - a0 + c, cy - b0), (cx - a0, cy - b0 + c), (cx - a0 - c, cy - b0)])], 255, cv2.LINE_AA)
    ink(o[b0:b1, a0:a1], m, colour, strength)
    return o
