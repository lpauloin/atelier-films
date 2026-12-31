"""Shapes drawn to a sixteenth of a pixel: filled outlines, strokes, discs, ellipses; and the curves they are made of.

Coordinates are real numbers in pixels: a drawing computed for one frame size lands at the same place, to a sixteenth
of a pixel, at another. Colours are BGR; widths in pixels, at least 1.

    fill(o, pts, coul)                       a filled outline
    stroke(o, pts, coul, ep, ferme)          a line through the points, closed or not
    disc(o, x, y, r, coul, ep)               a disc, or a circle of width ep
    ellipse(o, x, y, rx, ry, coul, …)        an ellipse or an arc of it, filled or of width ep
    quadratic(p0, p1, p2, n)                 n points of the quadratic Bézier curve from p0 to p2, pulled towards p1
    blade(p0, p1, p2, width, …)               the outline of a leaf or petal along such a curve
    placed(pts, x, y, s, ang)                a shape drawn in local units (y upwards) brought to pixels

This module needs neither a film nor the engine.
"""

import math

import cv2
import numpy as np

SHIFT = 4  # OpenCV draws in 1 / 2**SHIFT of a pixel


def _fixed(v):
    return int(round(v * 16))


def _width(ep):
    return max(1, int(round(ep)))


def fill(o, pts, colour):
    """Fill the outline `pts` (rows of x, y) in the image o."""
    cv2.fillPoly(o, [np.int32(np.round(np.asarray(pts, np.float64) * 16))], colour, cv2.LINE_AA, SHIFT)


def stroke(o, pts, colour, ep=1.0, closed=False):
    """Draw the line through `pts`, ep pixels wide; ferme = closed back onto its first point."""
    cv2.polylines(o, [np.int32(np.round(np.asarray(pts, np.float64) * 16))], closed, colour, _width(ep), cv2.LINE_AA, SHIFT)


def disc(o, x, y, r, colour, ep=-1):
    """Draw a disc of radius r at (x, y); ep >= 0: only its circle, ep pixels wide."""
    cv2.circle(o, (_fixed(x), _fixed(y)), max(1, _fixed(r)), colour, ep if ep < 0 else _width(ep), cv2.LINE_AA, SHIFT)


def ellipse(o, x, y, rx, ry, colour, ang=0.0, ep=-1, a0=0, a1=360):
    """Draw an ellipse of radii rx, ry turned by ang degrees, from angle a0 to a1; ep >= 0: only its line, ep pixels wide."""
    cv2.ellipse(o, (_fixed(x), _fixed(y)), (max(1, _fixed(rx)), max(1, _fixed(ry))), ang, a0, a1, colour, ep if ep < 0 else _width(ep), cv2.LINE_AA, SHIFT)


def quadratic(p0, p1, p2, n=14):
    """n points of the quadratic Bézier curve from p0 to p2 with control point p1."""
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * t * (1 - t) * np.asarray(p1, float) + t * t * np.asarray(p2, float)


def blade(p0, p1, p2, width, n=16, teeth=0, tip=0.8):
    """Outline of a blade-shaped leaf along the curve p0, p1, p2 (a petal, a long leaf): half-width width, teeth = number of teeth of a serrated leaf, tip = how far the widest part is pushed towards the tip."""
    s = quadratic(p0, p1, p2, n)
    d = np.gradient(s, axis=0)
    nn = np.stack([-d[:, 1], d[:, 0]], 1)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
    t = np.linspace(0, 1, n)
    w = width * np.sin(np.pi * t**tip) ** 0.8
    if teeth:
        w = w * (1 + 0.28 * np.abs(np.sin(t * np.pi * teeth)))
    return np.vstack([s + nn * w[:, None], (s - nn * w[:, None])[::-1]])


def placed(pts, x, y, s, ang=0.0):
    """Points in local units (y upwards) -> pixels: origin at (x, y), scale s, rotation ang (degrees, 0 = upwards)."""
    a = math.radians(ang)
    p = np.asarray(pts, float)
    return np.stack([x + s * (p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)), y - s * (-p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a))], 1)
