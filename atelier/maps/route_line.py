"""The line of a trip on a map: arcs between stops, lengths along the line, the part already travelled, dashes, sub-pixel strokes.

A library, not a tool. Points are arrays of (x, y) rows, in any plane unit (pixels, kilometres):

    from atelier.maps import route_line as route
    leg = route.arc(a, b, 0.10)                  # 60 points from a to b, bent by a tenth of the distance
    drawn, tip = route.cut(leg, 0.4)             # the first 40 % of its length, and where it stops
    for start, end in route.dashes(leg, 22, 12): # a dash of 12 every 22
        ...
    route.stroke(image, drawn, ((255, 255, 255), 8), ((45, 40, 205), 3))  # a white edge under a red line

Used by `light_map`, `itinerary`, `sea_chart` and `topo_map`. This module needs neither a film nor the engine.
"""

import cv2
import numpy as np

SUBPIXEL = 3  # lines are drawn in eighths of a pixel (the `shift` of OpenCV)


# ---------- geometry


def arc(a, b, sag, n=60, upto=1.0):
    """Return n points from a towards b on an arc that bulges by `sag` (a fraction of the distance, to the right of travel when positive).

    `upto`: stop at this fraction of the leg (the n points are spread over the part drawn).
    """
    t = np.linspace(0, upto, n)[:, None]
    d = b - a
    normal = np.array([-d[1], d[0]]) * sag
    return a * (1 - t) + b * t + normal * np.sin(np.pi * t)


def alternate(i, sag):
    """Return the sag of leg number i of a trip: to one side, then the other, so that a trip does not look like a rainbow."""
    return sag if i % 2 else -sag


def lengths(P):
    """Return the cumulated lengths along the line P: 0 at its first point, its whole length at the last."""
    return np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


def cut(P, q):
    """Return the line P cut at the fraction q of its length: (points drawn, tip)."""
    L = lengths(P)
    s = q * L[-1]
    i = int(np.searchsorted(L, s))
    i = min(max(i, 1), len(P) - 1)
    f = (s - L[i - 1]) / max(L[i] - L[i - 1], 1e-6)
    h = P[i - 1] + (P[i] - P[i - 1]) * min(1, max(0, f))
    return np.vstack([P[:i], h]), h


def point_at(P, L, s):
    """Return the point (x, y) at the length s along the line P, whose cumulated lengths are L."""
    return np.array([np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])])


# ---------- dashes


def dash_spans(total, period, dash):
    """Return the (start, end) lengths of the dashes along a line of length `total`: one dash of length `dash` every `period`."""
    spans = []
    x = 0.0
    while x < total:
        spans.append((x, min(total, x + dash)))
        x += period
    return spans


def dashes(P, period, dash):
    """Return the dashes along the line P as (start point, end point) pairs: one dash of length `dash` every `period`."""
    L = lengths(P)
    return [(point_at(P, L, a), point_at(P, L, b)) for a, b in dash_spans(L[-1], period, dash)]


def dashed_segments(P, step):
    """Return the indices k of the segments P[k]..P[k+1] to draw so that a densely sampled line looks dashed: `step` on, `step` off."""
    L = lengths(P)
    return [k for k in range(len(P) - 1) if int(L[k] / step) % 2 == 0]


# ---------- drawing


def fixed(P, low=None, high=None):
    """Return the points as whole numbers of eighths of a pixel, for the drawing functions of OpenCV with shift=3.

    `low`, `high`: clip the coordinates first (OpenCV misdraws very large numbers).
    """
    return np.int32((P if low is None else np.clip(P, low, high)) * 8)


def stroke(image, P, *passes, low=None, high=None):
    """Draw the line P (pixels) in the image, once per (colour, width) pass: an edge first, then the line itself."""
    points = [fixed(P, low, high)]
    for colour, width in passes:
        cv2.polylines(image, points, False, colour, width, cv2.LINE_AA, SUBPIXEL)
