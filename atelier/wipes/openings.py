"""An opening grows in the image and shows the next one: a ringed circle, an eye, an arch, a paper flower, a light that spreads, a window the camera enters.

iris, eye, arch, flower…                    an opening drawn in the middle (see each function)
light_spread(A, B, k, x, y, strength)       B gains on A from the point (x, y), by a very soft, irregular edge, like a light
from_light(A, B, e, x, y, strength)         the same as a transition: B opens from a light of A (the sun, a reflection)
portal(A, B, e, x, y, rx, ry, …)            the camera enters an area of A (an arch, a window, a lens) where B already is
outline_portal(A, B, e, outlines, …)        the same through areas given by their outlines, in pixels of the frame
lens_portal(name, contours, …)              a transition for a shot: the reflection grows in the real lenses of the glasses of
                                            the photo `name`, shown by a drifting full-frame view, and the camera enters the first
"""

import functools
import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.compose.easing import step_between
from atelier.core import effects
from atelier.core.engine import smooth, ease_out
from atelier.core.photos import paste


def iris(A, B, e, ring=effects.YELLOW):
    """A circle opens in the middle, ringed with the colour `ring` (BGR)."""
    H, W = A.shape[:2]
    r = int(smooth(e) * math.hypot(W, H) * 0.53)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (W // 2, H // 2), r, 255, -1, cv2.LINE_AA)
    o = paste(A.copy(), B, m, 0, 0)
    if 0 < e < 1:
        cv2.circle(o, (W // 2, H // 2), r, ring, max(2, int(H * 0.014)), cv2.LINE_AA)
    return o


def eye(A, B, e, rim=(124, 48, 22), white=(238, 244, 244), blue=(220, 180, 86), pupil=(30, 20, 16), glint=None):
    """A round eye (a blue-glass amulet) grows in the middle of A; its pupil opens on B.

    rim, white, blue, pupil: its colours from the outside in (BGR). glint(o, x, y, rx, ry) draws the highlight on the glass.
    """
    H, W = A.shape[:2]
    x, y = W / 2, H / 2
    R = H * 0.30 * ease_out(e / 0.38, 3) if e < 0.42 else H * 0.30 * math.exp((e - 0.42) / 0.58 * math.log(19.0))
    o = A.copy()
    if R < 2:
        return o
    sh = np.zeros((H, W), np.uint8)
    if R < H:
        cv2.circle(sh, (int(x + R * 0.04), int(y + R * 0.07)), int(R * 1.03), 255, -1, cv2.LINE_AA)
        o = (o * (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), H * 0.012)[..., None].astype(np.float32) / 255)).astype(np.uint8)
    for rr, c in ((1.0, rim), (0.62, white), (0.42, blue)):
        cv2.circle(o, (int(x), int(y)), int(min(R * rr, 3 * W)), c, -1, cv2.LINE_AA)
    if R < H * 1.5 and glint:
        glint(o, x - R * 0.46, y - R * 0.56, R * 0.24, R * 0.10)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(x), int(y)), int(min(R * 0.20, 3 * W)), 255, -1, cv2.LINE_AA)
    if e < 0.42:
        cv2.circle(o, (int(x), int(y)), int(R * 0.20), pupil, -1, cv2.LINE_AA)
        return o
    k = smooth((e - 0.42) / 0.10)
    mm = (m.astype(np.float32) / 255)[..., None]
    return (o * (1 - mm) + (B * k + np.array(pupil, np.float32) * (1 - k)) * mm).astype(np.uint8)


def arch(A, B, e, shape, rule=None):
    """An arch-shaped vignette holding B grows from the middle until it fills the screen.

    shape(w, h) -> (mask uint8 h x w, outline as points) draws the arch; rule(o, mask float 0..1) -> o lays the rule that
    borders it (gold, ink…), nothing when None.
    """
    H, W = A.shape[:2]
    k = smooth(e) ** 1.6
    h = int(H * (0.30 + 3.3 * k))
    w = int(h * 0.60)
    m, c = shape(w, h)
    cx, cy = W * (0.5), H * (0.52 + 0.9 * k)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    M = np.zeros((H, W), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb > xa and yb > ya:
        M[ya:yb, xa:xb] = m[ya - y0 : yb - y0, xa - x0 : xb - x0]
    f = (M.astype(np.float32) / 255 * min(1.0, e * 6))[..., None]
    o = (A * (1 - f) + B * f).astype(np.uint8)
    if e < 0.97 and rule:
        line = np.zeros((H, W), np.float32)
        cv2.polylines(line, [np.int32(c + (x0, y0))], False, 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        cv2.line(line, (x0, y0 + h), (x0 + w, y0 + h), 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        o = rule(o, line * min(1.0, e * 6))
    return o


@functools.lru_cache(2)
def flower(W, H, n=8):
    """Distance field of a flower with n petals centred in the frame: a threshold r on it cuts a flower of radius about r (in frame heights)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (x - W / 2) / H
    y = (y - H / 2) / H
    return (np.hypot(x, y) / (0.80 + 0.20 * np.abs(np.cos(n * (np.arctan2(y, x) + 0.2) / 2)) ** 0.7)).astype(np.float32)


def flower_hole(A, B, e, papers=((189, 187, 108), (55, 164, 240), (214, 236, 247))):
    """A flower-shaped hole opens in the page A, through thicknesses of coloured paper (`papers`, BGR, from the deepest up); each layer casts a shadow on the next. B is underneath."""
    if e <= 0.001:
        return A
    H, W = A.shape[:2]
    f = flower(W, H)
    o = B.astype(np.float32)
    px = 1.6 / H
    R = 1.42
    n = len(papers)
    for i, c in enumerate((*papers, None)):
        r = easing.smootherstep(e * 1.28 - 0.07 * (n - i)) * R
        m = np.clip((f - r) / px + 0.5, 0, 1)
        s = np.clip(1 - (r - f) / 0.045, 0, 1) * (f < r) * 0.5
        o = o * (1 - s[..., None])
        C = A if c is None else np.float32(c)[None, None] * (1.0 - 0.10 * np.clip((f - r) / 0.1, 0, 1))[..., None]
        o = o * (1 - m[..., None]) + C * m[..., None]
    return np.clip(o, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- a light that spreads
@functools.lru_cache(4)
def _soft_noise(W, H, g=3):
    r = np.random.default_rng(g)
    grids = ((5, 0.5), (11, 0.28), (26, 0.15), (60, 0.07))
    return sum(k * cv2.resize(r.random((c * 9 // 16 + 2, c + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for c, k in grids)


def light_spread(A, B, k, x, y, strength=0.45):
    """B opens from the point (x, y), fractions of the frame, by a very soft and irregular edge, like a light that gains ground; k from 0 to 1.

    strength = the glow added on the edge while it moves.
    """
    H, W = A.shape[:2]
    h, w = H // 4, W // 4
    Yq, Xq = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((Xq / w - x), (Yq / h - y) * H / W) / 1.15
    r = r + (_soft_noise(w, h) - 0.5) * 0.28
    m = step_between(np.float32(k * 1.75) - r, 0, 0.62)
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    a, b = A.astype(np.float32), B.astype(np.float32)
    o = a * (1 - m) + b * m
    return np.clip(o + strength * 30 * m * (1 - m) * np.float32([0.55, 0.85, 1.0]), 0, 255).astype(np.uint8)


def from_light(A, B, e, x=0.5, y=0.5, strength=0.8):
    """B opens from a light of A at (x, y), fractions of the frame: the sun, a reflection, a lamp."""
    return light_spread(A, B, smooth(e), x, y, strength)


# ---------------------------------------------------------------- an area of the image the camera enters
def _placed(o, cx, cy, z, X, Y, W, H, flags=cv2.INTER_LINEAR):
    return cv2.warpAffine(o, np.float32([[z, 0, X - cx * z], [0, z, Y - cy * z]]), (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def portal(A, B, e, x, y, rx, ry, angle=0.0, tint=None, second=None, corner=2.4, arrival=1.10):
    """The camera enters an area of A where B already is: the lens of a pair of glasses, an arch, an opening.

    The area: centre (x, y), half axes rx (fraction of the width) and ry (fraction of the height), turned by `angle`
    degrees; corner: 2 = an ellipse, more = a rounded rectangle. tint = (b, g, r) of the glass B is first seen through;
    second = (dx, dy), a second area beside the first that shows the same image; arrival = how much larger than its
    window B is when the camera reaches it.
    """
    H, W = A.shape[:2]
    u = e
    z1 = max(0.5 / rx, 0.5 / ry) * 1.45
    g = u**1.55 if u < 1 else 1.0
    z = math.exp(math.log(z1) * g)
    X = x * W + (W / 2 - x * W) * step_between(np.float32(u), 0.0, 0.85)
    Y = y * H + (H / 2 - y * H) * step_between(np.float32(u), 0.0, 0.85)
    X, Y = float(X), float(Y)
    o = _placed(A, x * W, y * H, z, X, Y, W, H, cv2.INTER_CUBIC if z < 3 else cv2.INTER_LINEAR)
    vis = float(step_between(np.float32(u), 0.02, 0.30))
    if vis <= 0:
        return o
    Yq, Xq = np.mgrid[0 : H // 2, 0 : W // 2].astype(np.float32)
    Xq, Yq = Xq * 2, Yq * 2
    co, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    res = o.astype(np.float32)
    for q, (dx, dy) in enumerate([(0.0, 0.0)] + ([second] if second else [])):
        cx, cy = X + dx * W * z, Y + dy * H * z
        if q and (cx < -W * rx * z * 1.2 or cx > W * (1 + rx * z * 1.2)):
            continue
        U, V = (Xq - cx) * co + (Yq - cy) * si, -(Xq - cx) * si + (Yq - cy) * co
        r = (np.abs(U / (rx * W * z)) ** corner + np.abs(V / (ry * H * z)) ** corner) ** (1 / corner)
        border = 0.10 + 0.10 * g
        m = cv2.resize(1 - step_between(r, 1 - border, 1.02), (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * vis
        zb = max(rx * z * 2, ry * z * 2) / 1.45 * arrival if u < 1 else 1.0
        zb = max(zb, 1.0) if u > 0.93 else zb
        k = float(step_between(np.float32(u), 0.70, 1.0))
        zb = zb * (1 - k) + 1.0 * k if zb > 1 else zb
        flags = cv2.INTER_AREA if zb < 0.6 else cv2.INTER_LINEAR
        wb = _placed(B, W / 2, H / 2, zb, cx * (1 - k) + W / 2 * k, cy * (1 - k) + H / 2 * k, W, H, flags).astype(np.float32)
        if tint:
            v = 1 - float(step_between(np.float32(u), 0.25, 0.75))
            wb = wb * (1 - v * 0.55) + wb.mean(-1, keepdims=True) * np.float32(tint) / 255 * v * 0.55
        res = res * (1 - m) + wb * m
    f = float(step_between(np.float32(u), 0.82, 1.0))
    return np.clip(res * (1 - f) + B.astype(np.float32) * f, 0, 255).astype(np.uint8)


def outline_portal(A, B, e, outlines, tint=(120, 60, 140), arrival=1.06):
    """The camera enters the first of several areas of A in which B is reflected; each area is given by its outline.

    outlines = [[(x, y), …], …] in pixels of the frame, as A shows them: the lenses of a pair of glasses, panes of a
    window. B grows in every area at once, tinted like the glass (tint, BGR) and shaded at the top by the frame of the
    glasses; the glass keeps its own reflections until the camera is through.
    """
    H, W = A.shape[:2]
    Q = [np.float32(c) for c in outlines]
    c0 = (Q[0].min(0) + Q[0].max(0)) / 2
    l0 = Q[0].max(0) - Q[0].min(0)
    u = float(e)
    z1 = max(W / l0[0], H / l0[1]) * 1.5
    z = math.exp(math.log(z1) * u**1.55)
    q = float(step_between(np.float32(u), 0.0, 0.85))
    P = c0 * (1 - q) + np.float32([W / 2, H / 2]) * q
    o = _placed(A, c0[0], c0[1], z, P[0], P[1], W, H, cv2.INTER_CUBIC if z < 3 else cv2.INTER_LINEAR)
    vis = float(step_between(np.float32(u), 0.02, 0.34))
    if vis <= 0:
        return o
    res = o.astype(np.float32)
    k = float(step_between(np.float32(u), 0.70, 1.0))
    for c in Q:
        g = (c - c0) * z + P
        lo, hi = g.min(0), g.max(0)
        ce, l = (lo + hi) / 2, hi - lo
        if hi[0] < 0 or lo[0] > W:
            continue
        m = np.zeros((H // 2, W // 2), np.float32)
        cv2.fillPoly(m, [np.round(g / 2 * 16).astype(np.int32)], 1.0, cv2.LINE_AA, 4)
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), max(1.0, 0.010 * l[0] / 2))
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * vis
        zb = max(l[0] / W, l[1] / H) * arrival
        zb = zb * (1 - k) + k
        zb = zb if k < 1 else 1.0
        flags = cv2.INTER_AREA if zb < 0.6 else cv2.INTER_LINEAR
        wb = _placed(B, W / 2, H / 2, zb, ce[0] * (1 - k) + W / 2 * k, ce[1] * (1 - k) + H / 2 * k, W, H, flags).astype(np.float32)
        r_ = 1 - float(step_between(np.float32(u), 0.30, 0.80))
        wb = wb * (1 - r_ * 0.45) + wb.mean(-1, keepdims=True) * np.float32(tint) / 255 * r_ * 0.45
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        shade = np.clip((yy * H - lo[1]) / max(1.0, l[1]), 0, 1)
        wb = wb * (1 - 0.45 * r_ * (1 - step_between(shade, 0.0, 0.35)))  # the top of the glass stays in the shade of the frame
        res = res * (1 - m) + (wb + o.astype(np.float32) * 0.55 * r_) * m  # the glass keeps its own reflections
    f = float(step_between(np.float32(u), 0.82, 1.0))
    return np.clip(res * (1 - f) + B.astype(np.float32) * f, 0, 255).astype(np.uint8)


def lens_portal(name, contours, tint=(120, 60, 140), arrival=1.06):
    """A transition for the shot that follows a drifting full-frame view of the photo `name`: the next image grows in its real lenses.

    contours = [[(x, y), …], …]: the outline of each lens, in fractions of the photo; the camera enters the first one.
    The outlines follow the drift of the view (`full_frame.DriftFrame`, forward), so they stay on the glasses. Give the
    result to the shot: `P(view, beats, openings.lens_portal("DSCF1234", LENSES), 1.7)`.
    """
    from atelier.core import photos
    from atelier.views import full_frame

    def tr(a, b, A, B, t, e, W, H):
        v = a.view
        d = a.t1 - a.t0 + 0.5
        u_ = min(1.0, max(0.0, t - a.t0 + 0.25) / d)
        im = photos.photo(name, min(v.read_max, int(W * v.read_factor)))
        h, w = im.shape[:2]
        s_, tx, ty = full_frame.drift_placement(name, w, h, u_, W, H, "forward", v.cy, v.strength)
        return outline_portal(A, B, e, [[(x * w * s_ + tx, y * h * s_ + ty) for x, y in c] for c in contours], tint, arrival)

    return tr
