"""Smooth curves through points: the uniform Catmull-Rom spline, and a polyline resampled at even steps.

    catmull_rom(points, n=8, ends="clamp", rounding="sum")   -> array (spans * n [+ 1], d)
    resample(points, n)                                        -> array (n, d), evenly spaced along the polyline
    monotone_keys(keys, n)                                     -> array (n, k), keyframes joined without overshoot
    gaussian_smooth(path, sigma)                               -> array, moving average of a trajectory, ends held

`points` is a sequence of k points of any dimension (2D for a drawing, 3D for a thread). The curve passes through
every point; each span between two points gives n samples at t = 0, 1/n … (n - 1)/n, and an open curve ends with the
last point itself, so that an open curve of k points has (k - 1) * n + 1 samples and a closed one k * n.

    ends      "clamp"    open curve, the first and the last point are repeated: it leaves and arrives with half
                         the speed of the first and last chord (hand-drawn outlines and rivers of the painted maps)
              "reflect"  open curve, a phantom point is mirrored beyond each end (2 P0 - P1): it leaves and arrives
                         along the chord at full speed (threads, the track of the board-game map)
              "closed"   the curve comes back to its first point
    rounding  the order in which the four terms of the cubic are added. It only changes the last bit of the floats,
              but the three copies this function replaces each had their own and a film must not move by a pixel:
              "sum"      0.5 (2b + (c - a) t + (q t) t + (3b - a - 3c + d) t^3)   the painted maps; new code uses this one
              "late"     same with the cubic term added as (3b - 3c + d - a)      the threads
              "square"   same as "sum" with the square term as q t^2              the board-game track
              (q = 2a - 5b + 4c - d; a, b, c, d = the four points around the span)
"""

import numpy as np


def _spans(points, ends):
    """The points padded for the chosen ends, and the number of spans."""
    p = np.asarray(points, float)
    if ends == "closed":
        return np.vstack([p[-1:], p, p[:2]]), len(p)
    if ends == "reflect":
        return np.vstack([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]), len(p) - 1
    if ends == "clamp":
        return np.vstack([p[:1], p, p[-1:]]), len(p) - 1
    raise ValueError(f"ends must be 'clamp', 'reflect' or 'closed', not {ends!r}")


def catmull_rom(points, n=8, ends="clamp", rounding="sum"):
    """The uniform Catmull-Rom curve through `points`, n samples per span (see the module for `ends` and `rounding`)."""
    if rounding not in ("sum", "late", "square"):
        raise ValueError(f"rounding must be 'sum', 'late' or 'square', not {rounding!r}")
    q, spans = _spans(points, ends)
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(spans):
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        cubic = (3 * b - 3 * c + d - a) if rounding == "late" else (-a + 3 * b - 3 * c + d)
        square = (2 * a - 5 * b + 4 * c - d) * t**2 if rounding == "square" else (2 * a - 5 * b + 4 * c - d) * t * t
        out.append(0.5 * ((2 * b) + (-a + c) * t + square + cubic * t**3))
    if ends != "closed":
        out.append(q[-2:-1])
    return np.vstack(out)


def resample(points, n):
    """n points evenly spaced along the polyline `points` (any dimension), from its first to its last point."""
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, p[:, k]) for k in range(p.shape[1])], 1)


def monotone_keys(keys, n):
    """Keyframes [(instant 0..1, values…)] -> array (n, k): each value passes smoothly through every key and never overshoots.

    Monotone cubic Hermite interpolation (Fritsch-Carlson tangents, zero at the two ends and wherever the slope changes
    sign), sampled at n instants from 0 to 1: a camera path that stops exactly on its keys.
    """
    K = np.array(keys, float)
    x, Y = K[:, 0], K[:, 1:]
    h = np.diff(x)[:, None]
    s = np.diff(Y, axis=0) / h
    m = np.zeros_like(Y)
    for i in range(1, len(x) - 1):
        ok = s[i - 1] * s[i] > 0
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        m[i] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, s[i - 1], 1) + w2 / np.where(ok, s[i], 1), 1), 0)
    u = np.linspace(0, 1, n)
    j = np.clip(np.searchsorted(x, u, side="right") - 1, 0, len(x) - 2)
    hh = h[j, 0]
    t = ((u - x[j]) / hh)[:, None]
    H = hh[:, None]
    return (2 * t**3 - 3 * t**2 + 1) * Y[j] + (t**3 - 2 * t**2 + t) * H * m[j] + (-2 * t**3 + 3 * t**2) * Y[j + 1] + (t**3 - t**2) * H * m[j + 1]


def gaussian_smooth(path, sigma):
    """Gaussian moving average of a trajectory (rows = frames, sigma in frames); the two ends are held, so the length is kept."""
    r = int(3 * sigma)
    k = np.exp(-((np.arange(-r, r + 1) / sigma) ** 2) / 2)
    k /= k.sum()
    p = np.pad(np.asarray(path, float), ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, i], k, "valid") for i in range(p.shape[1])], 1)
