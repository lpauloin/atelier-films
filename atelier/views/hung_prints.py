"""Prints hung on a cord in front of a cloth: scrolls that unroll, a rope line the camera sweeps along, two facing columns that meet in a knot.

    soft_backdrop(W, H, f)      a picture file darkened, blurred and vignetted, a quarter larger than the frame, to drift over
    scroll_mount(n, h, …)       photo n mounted as a hanging scroll h pixels high
    small_print(n, h, margin)   photo n whole, as a print with a margin, h pixels high
    half_print(n, W, H, cy, …)  photo n cropped as little as possible to fit in half the frame, with a margin

    HangingScrolls   vertical photos mounted as scrolls, each one unrolls in turn
    RopeLine         prints hanging from the cord; the camera sweeps from one to the next and stops on the beat
    FacingColumns    two stories face to face: two columns of prints moving in opposite directions
    KnotReveal       the two cords of a FacingColumns come together, tie a knot, then part to reveal a shared photo

A theme gives `cord(o, xc, r, y0, y1, shadow, vertical)`, which draws its cord (see `compose.cord.draw`), and its colours.
"""

import functools
import math

import cv2
import numpy as np

from atelier.compose import paste
from atelier.compose.easing import smootherstep
from atelier.core.photos import photo


@functools.lru_cache(4)
def soft_backdrop(W, H, f):
    """The picture file f at 1.25 times the frame, blurred, halved in brightness and darkened towards its corners."""
    a = cv2.imread(f)
    a = cv2.resize(a, (int(W * 1.25), int(H * 1.25)), interpolation=cv2.INTER_AREA).astype(np.float32)
    y, x = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    v = 1 - 0.55 * np.clip(np.hypot(x / a.shape[1] - 0.5, y / a.shape[0] - 0.5) * 1.5, 0, 1) ** 1.6
    return np.clip(cv2.GaussianBlur(a, (0, 0), W / 900) * 0.50 * v[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- scrolls
@functools.lru_cache(16)
def scroll_mount(n, h, silk=(228, 200, 160), band=(74, 34, 14), fillet=(74, 170, 222)):
    """Mounted scroll h pixels high: whole photo, `fillet` line around it, `silk` cloth with its grain, `band` at top and bottom (BGR)."""
    a = photo(n, int(h * 1.3))
    hp = int(h * 0.84)
    k = hp / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    b = int(0.030 * h)
    hp, wp = a.shape[:2]
    w = wp + 2 * b
    o = np.zeros((h, w, 3), np.float32) + np.float32(silk)
    g = np.random.default_rng(3).normal(0, 1, (h, w)).astype(np.float32)
    o += (cv2.GaussianBlur(g, (0, 0), 5, sigmaY=0.6) * 14)[..., None]
    y0 = int(0.075 * h)
    o[: int(0.045 * h)] = band
    o[-int(0.055 * h) :] = band
    f = max(2, h // 300)
    o = np.ascontiguousarray(np.clip(o, 0, 255).astype(np.uint8))
    for y in (int(0.045 * h), h - int(0.055 * h)):
        cv2.line(o, (0, y), (w, y), fillet, f)
    cv2.rectangle(o, (b - 2 * f, y0 - 2 * f), (b + wp + 2 * f, y0 + hp + 2 * f), fillet, f, cv2.LINE_AA)
    o[y0 : y0 + hp, b : b + wp] = a
    return o


class HangingScrolls:
    """Vertical photos mounted as scrolls hanging from the cord; each one unrolls in turn in front of the cloth `background` (a picture file).

    ns = the photos; gap = seconds between two scrolls; height = height of a scroll as a fraction of the frame; duration = seconds
    a scroll takes to unroll. A theme gives `mount(n, h)` (see `scroll_mount`) and `cord`.
    """

    wood = (88, 44, 22)  # the rods (BGR)
    gold = (74, 170, 222)  # their ends

    def __init__(s, ns, background, gap=0.45, height=0.90, duration=1.5):
        s.ns, s.f, s.ec, s.h, s.du = ns, background, gap, height, duration
        s.form = "scrolls"

    def mount(s, n, h):
        return scroll_mount(n, h)

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        u = t / (d - 0.5)
        F = soft_backdrop(W, H, s.f)
        fx, fy = int(0.10 * W + 0.05 * W * u), int(0.12 * H)
        o = F[fy : fy + H, fx : fx + W].copy()
        h = int(s.h * H)
        L = [s.mount(n, h) for n in s.ns]
        wt = [a.shape[1] for a in L]
        g = min(0.06 * W, (W * 0.96 - sum(wt)) / (len(L) + 0.6))
        x = (W - sum(wt) - g * (len(L) - 1)) / 2
        y0 = int(0.055 * H)
        for i, a in enumerate(L):
            e = smootherstep((t - 0.1 - i * s.ec) / s.du)
            r = 0.017 * H * (1.55 - 0.55 * e)
            y1 = int(y0 + h * (0.03 + 0.97 * e))
            xi = int(x + (1 - 2 * (i % 2)) * 0.002 * W * math.sin(1.1 * t + i))
            w = wt[i]
            m = int(0.03 * H)
            so = o[max(0, y0 - 4) : min(H, y1 + m), max(0, xi) : min(W, xi + w + m)]
            k = np.zeros(so.shape[:2], np.float32)
            k[m // 2 :, m // 2 : -m // 2] = 1
            k = cv2.GaussianBlur(k, (0, 0), m / 3.2)
            so[:] = (so * (1 - 0.60 * k[..., None])).astype(np.uint8)
            for sg in (0, 1):
                X = np.arange(H, dtype=np.float32)
                xa = xi + w / 2
                xb = xi + w * (0.12 if sg == 0 else 0.88)
                s.cord(o, xa + (xb - xa) * np.clip((X + 0.02 * H) / (y0 + 0.02 * H), 0, 1.2), 0.0030 * W, 0, y0 + 2, 0.3)
            o[y0:y1, xi : xi + w] = a[: y1 - y0]
            b = int(0.05 * H)  # shadow of the paper rolling up
            if e < 1:
                z = o[max(y0, y1 - b) : y1, xi : xi + w]
                z[:] = (z * (1 - 0.5 * np.linspace(0, 1, z.shape[0])[:, None, None] ** 2)).astype(np.uint8)
            for yy, rr in ((y0, 0.011 * H), (y1, r)):  # dark wooden rods with gilded ends
                Y = np.arange(int(yy - rr), int(yy + rr) + 1)
                Y = Y[(Y >= 0) & (Y < H)]
                v = (Y - yy) / rr
                lu = np.clip(0.35 + 0.75 * np.sqrt(np.clip(1 - v * v, 0, 1)) * (1 - 0.55 * v), 0, 1.3)[:, None, None]
                e_ = int(0.022 * H)
                o[Y, xi - e_ : xi + w + e_] = np.clip(np.float32(s.wood) * lu, 0, 255)
                for q in (slice(xi - e_, xi - e_ // 3), slice(xi + w + e_ // 3, xi + w + e_)):
                    o[Y, q] = np.clip(np.float32(s.gold) * lu, 0, 255)
            x += w + g
        return o


# ---------------------------------------------------------------- rope line
@functools.lru_cache(12)
def small_print(n, h, margin=(228, 240, 246)):
    """Whole photo as a small print h pixels high, with a `margin` border (BGR)."""
    a = photo(n, int(h * 1.6))
    m = round(0.022 * h)
    hi = h - 2 * m
    a = cv2.resize(a, (round(a.shape[1] * hi / a.shape[0]), hi), interpolation=cv2.INTER_AREA)
    return paste.with_border(a, m, margin)


class RopeLine:
    """The rope line: the prints hang from the cord in front of the cloth; the camera sweeps from one to the next, stops on the beat, the prints swing by inertia.

    ns = names, stops = duration of each stop in seconds (sweep included), background = picture file of the cloth, direction = 1 to the
    right, -1 to the left, height = height of a print, sweep = seconds of a sweep. A theme gives `cord` and may give
    `print_of(n, h)`.
    """

    def __init__(s, ns, stops, background, direction=1, height=0.80, sweep=0.62):
        s.ns, s.ar, s.f, s.direction, s.h, s.fi = ns, stops, background, direction, height, sweep
        s.form = "rope_line"

    def print_of(s, n, h):
        return small_print(n, h)

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def cam(s, t):
        """position of the camera, in prints, t seconds into the shot"""
        T = np.r_[0, np.cumsum(s.ar)]
        x = 0.0
        for k in range(1, len(s.ns)):
            x += smootherstep((t - T[k] + s.fi * 0.5) / s.fi)
        return x + 0.035 * (t / T[-1] - 0.5)  # never quite still

    def one_frame(s, t, W, H):
        """the frame at one instant, without motion blur"""
        c = s.cam(t)
        h = round(s.h * H)
        L = [s.print_of(n, h) for n in s.ns]
        step = max(a.shape[1] for a in L) + 0.10 * W
        F = soft_backdrop(W, H, s.f)
        fw = F.shape[1] - W
        n = len(L)
        fx = int(fw * (0.5 + s.direction * 0.42 * (2 * c / max(1, n - 1) - 1)))
        fx = min(fw, max(0, fx))
        fy = int(0.12 * H)
        o = F[fy : fy + H, fx : fx + W].copy()
        T = np.r_[0, np.cumsum(s.ar)]
        X = np.arange(W, dtype=np.float32)
        y0 = 0.085 * H
        co = lambda x: y0 + 0.018 * H * np.cos((x - W / 2 + s.direction * c * step) * 2 * np.pi / step)  # noqa: E731  (the cord sags under each print)
        for i, a in enumerate(L):
            xc = W / 2 + s.direction * (i - c) * step
            w = a.shape[1]
            if xc + w * 0.7 < 0 or xc - w * 0.7 > W:
                continue
            g = 0.0
            for k in range(1, n):
                u = t - T[k]
                g += math.exp(-2.6 * max(0, u)) * math.sin(6.2 * max(0, u)) * (u > 0) - 0.55 * math.sin(math.pi * min(1, max(0, (u + s.fi * 0.5) / s.fi))) * (
                    u <= s.fi * 0.5
                )
            g = -s.direction * 2.1 * g + 0.22 * math.sin(1.3 * t + i)
            y = float(co(np.float32(xc))) + 0.004 * H
            M = cv2.getRotationMatrix2D((w / 2, 0.0), g, 1.0)
            M[0, 2] += xc - w / 2
            M[1, 2] += y
            o = paste.hang_print(o, a, M, (0.010 * W, 0.020 * H), 0.62)
        return s.cord(o, co(X).astype(np.float32), 0.0052 * W, 0, W, 0.5, False)

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        v = abs(s.cam(t + 0.008) - s.cam(t - 0.008)) * 0.7 * W
        n = int(min(21, 1 + v // (0.0045 * W)))  # motion blur: average of several instants within the shutter opening
        if n < 2:
            return s.one_frame(t, W, H)
        return np.clip(sum(s.one_frame(t + ((k + 0.5) / n - 0.5) / 60, W, H).astype(np.float32) for k in range(n)) / n + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- two facing columns
@functools.lru_cache(24)
def half_print(n, W, H, cy, margin=(228, 240, 246)):
    """Photo n cropped as little as possible to fit between 3:4 and 7:5 (cy = centre kept vertically, as a fraction), with a `margin` border, within half the width of the frame."""
    a = photo(n, int(W * 0.62))
    h, w = a.shape[:2]
    r = w / h
    if r < 0.75:
        q = int(w / 0.75)
        y = int(min(h - q, max(0, cy * h - q / 2)))
        a = a[y : y + q]
    elif r > 1.42:
        q = int(h * 1.42)
        x = (w - q) // 2
        a = a[:, x : x + q]
    k = min(0.452 * W / a.shape[1], 0.765 * H / a.shape[0])
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = round(0.012 * H)
    return paste.with_border(a, m, margin)


class FacingColumns:
    """Two stories mirrored: two vertical cords, two columns of prints moving in opposite directions, face to face at each stop.

    pairs = [(left photo, right photo, left cy, right cy)]; the left column goes up, the right one goes down, and each pair
    stops face to face. stops in seconds, background = picture file of the cloth, dates = (left, right) written under the columns,
    sweep = seconds of a move, comes_in = the first pair comes in. A theme gives `cord` and `date_plate(text, H)` -> [h, w, 4]
    float BGRA.
    """

    def __init__(s, pairs, stops, background, dates, sweep=0.60, comes_in=True):
        s.p, s.ar, s.f, s.da, s.fi, s.comes_in = pairs, stops, background, dates, sweep, comes_in
        s.form = "mirror"

    def print_of(s, n, W, H, cy):
        return half_print(n, W, H, cy)

    def date_plate(s, text, H):
        raise NotImplementedError

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def cam(s, t):
        """position of the columns, in pairs, t seconds into the shot"""
        T = np.r_[0, np.cumsum(s.ar)]
        x = -1 + smootherstep((t + 0.12) / 0.55) if s.comes_in else 0.0
        for k in range(1, len(s.p)):
            x += smootherstep((t - T[k] + s.fi * 0.5) / s.fi)
        return x + 0.016 * (t / T[-1] - 0.5)

    def one_frame(s, c, t, W, H, threads=True, dates=1.0):
        """the frame with the columns at position c; threads = draw the cords; dates = opacity of the dates"""
        F = soft_backdrop(W, H, s.f)
        o = F[int(0.12 * H) : int(0.12 * H) + H, int(0.12 * W) : int(0.12 * W) + W].copy()
        T = np.r_[0, np.cumsum(s.ar)]
        for side, x0, sg in ((0, 0.254 * W, 1), (1, 0.746 * W, -1)):
            if threads:
                s.cord(o, np.full(H, x0, np.float32) + 0.004 * W * np.sin(np.arange(H, dtype=np.float32) / H * 7 + 1.5 * t + side * 2), 0.0052 * W, 0, H, 0.5)
            for i, p in enumerate(s.p):
                yc = 0.452 * H + sg * (i - c) * 1.02 * H
                a = s.print_of(p[side], W, H, p[2 + side])
                h, w = a.shape[:2]
                if yc + h * 0.6 < 0 or yc - h * 0.6 > H:
                    continue
                g = 0.35 * math.sin(1.4 * t + i + 2 * side) + sum(1.5 * math.exp(-3.0 * (t - z)) * math.sin(7 * (t - z)) for z in T[1:-1] if t > z) * (
                    1 if side else -1
                )
                M = cv2.getRotationMatrix2D((w / 2, h / 2), g, 1.0)
                M[0, 2] += x0 - w / 2
                M[1, 2] += yc - h / 2
                o = paste.hang_print(o, a, M, (0.008 * W, 0.018 * H), 0.60)
            if s.da and dates > 0.01:
                a = s.date_plate(s.da[side], H)
                h, w = a.shape[:2]
                x, y = int(x0 - w / 2), int(0.888 * H)
                k = a[..., 3:] / 255 * dates
                o[y : y + h, x : x + w] = np.clip(o[y : y + h, x : x + w] * (1 - k) + a[..., :3] * k, 0, 255).astype(np.uint8)
        return o

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        v = abs(s.cam(t + 0.008) - s.cam(t - 0.008)) * H
        n = int(min(21, 1 + v // (0.009 * H)))
        if n < 2:
            return s.one_frame(s.cam(t), t, W, H)
        return np.clip(sum(s.one_frame(s.cam(t + ((k + 0.5) / n - 0.5) / 60), t, W, H).astype(np.float32) for k in range(n)) / n + 0.5, 0, 255).astype(np.uint8)


class KnotReveal:
    """The two columns of `mirror` (a FacingColumns) leave, the two cords come together, tie a knot, then part to reveal the shared photo `end` (a view with `bare`)."""

    def __init__(s, mirror, end):
        s.m, s.end = mirror, end
        s.form = "knotted"

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        return s.m.cord(o, xc, r, y0, y1, shadow, vertical)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        d -= 0.5
        n = len(s.m.p)
        e = smootherstep(t / 0.75)
        T0 = sum(s.m.ar)
        c = n - 1 + 1.05 * e
        y = np.arange(H, dtype=np.float32) / H
        z = lambda a: 1 - (1 - min(1.0, max(0.0, a))) ** 3  # noqa: E731
        A = 0.246 * (1 - z((t - 0.15) / 0.95)) + 0.0062 * z((t - 0.15) / 0.95)
        opens = smootherstep((t - 1.65) / 0.85)
        tw = 2 * np.pi * 5.5 * z((t - 0.55) / 0.95) * (1 - opens)
        ph = tw * (y - 0.5)
        sway = 0.010 * np.sin(7 * y + 2.2 * t) * (A / 0.246)
        xa, xb = W * (0.5 - A * np.cos(ph) + sway), W * (0.5 + A * np.cos(ph) - sway)
        o = s.m.one_frame(c, T0 + t, W, H, False, 1 - z(t / 0.5)) if opens < 1 else None
        if opens > 0:
            P = s.end.bare(max(0.0, t - 1.65) / max(0.1, d - 1.65), W, H)
            if opens >= 1:
                return P
            l = 0.56 * W * opens
            b = 0.030 * W * math.sin(math.pi * opens) * np.sin(5 * y + 3 * t)
            xa, xb = xa - l + b, xb + l + b
            X = np.arange(W, dtype=np.float32)[None]
            m = (np.clip(X - xa[:, None] + 0.5, 0, 1) * np.clip(xb[:, None] - X + 0.5, 0, 1))[..., None]
            o = np.clip(o * (1 - m) + P * m, 0, 255).astype(np.uint8)
        r = 0.0072 * W
        s.cord(o, xb.astype(np.float32), r)
        s.cord(o, xa.astype(np.float32), r)
        de = np.sin(ph) > 0  # braid: each thread passes over in turn
        if tw > 0.5:
            i = np.flatnonzero(np.diff(np.r_[0, de.astype(int), 0]))
            for a, b in zip(i[::2], i[1::2]):
                s.cord(o, xb.astype(np.float32), r, a, b, 0.0)
        return o
