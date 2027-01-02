"""The corner marker of a journey film: the whole route in small, the place and the date, over every photo of a stage.

A film that follows a route shows its big map between the stages (terrain/journey_map.py). While the photos of a
stage are on screen, this marker stays in the bottom left corner: the thread of the whole journey as a thin white
line, the part already travelled in colour, a dot where we are, and beside it the name of the place and the day.
It is laid over the finished frame (`engine.OVERLAY`), so it never moves, even while one photo wipes into the next.

    from atelier.core import engine
    from atelier.maps import thread_marker

    thread = thread_marker.Thread(points, {"harbour": (0.0, 42.5), "pass": (42.5, 97.0)})   # or Thread.of_plan(plan)
    PLACES = {"town": "THE TOWN", "harbour": "THE HARBOUR", "pass": "THE PASS"}

    def film():
        shots = [*thread_marker.tag("harbour", P(…), P(…), day="JUNE 3"), *thread_marker.tag("pass", P(…), day="JUNE 4")]
        engine.OVERLAY = thread_marker.overlay(thread, PLACES)
        return [Chapter("the trip", "MUSIC", 0, shots)]

    Thread(points, legs, total=None, font=None, colour=…, dot=…)
                                       `points`: the route, rows of (x, y) in any plane unit, y pointing north;
                                       `legs`: {stage: (start, end)} of the leg that REACHES each stage, measured
                                       along the route in the unit of `total` (default: the largest end); a stage
                                       that no leg reaches is the starting point
    Thread.of_plan(plan, …)            the same from a plan of `terrain/journey_map.plan`
    thread.small(stage, h, part)       the thread `h` pixels high, travelled up to `stage` (`part` of its leg):
                                       (colour layer, opacity), float arrays
    marker(image, thread, stage, place, day, alpha, part, reached)
                                       the frame with the marker: thread, place in white, day under it; `part` < 1
                                       while the leg that reaches the stage is still being travelled on screen
                                       (the dot then goes on from `reached`, where the big map left it)
    tag(stage, *shots, day=None, moving=(), skip=())
                                       marks shots as belonging to a stage -> the shots; `day`: one text for all,
                                       or one per shot (a shot without a day takes the day of the next one that
                                       has one); `moving`: ranks of the shots during which the dot still travels
                                       (the 3D leg that arrives at the stage); `skip`: ranks left without marker
    overlay(thread, places, reached=None)
                                       the function to give to `engine.OVERLAY`: fades the marker in and out
                                       when the stage changes, keeps it still across the transitions inside a stage

The corner is darkened softly under the marker, like the vignetting of a lens: it reads on every photo, with no
frame around it. Days are texts the montage chooses (`sorting/chronology.py` gives the true day of each photo).
This module needs no film; it reads the fonts of the engine settings.
"""

import bisect

import cv2
import numpy as np

from atelier.core import settings
from atelier.maps.map_labels import word

RED = (38, 44, 232)  # the part of the route already travelled (BGR)
DOT = (34, 40, 232)  # where we are
OVERSAMPLE = 4  # the small thread is drawn four times larger, then reduced


def _smoothstep(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def _quintic(u):
    t = min(1.0, max(0.0, u))
    return t * t * t * (t * (6 * t - 15) + 10)


class Thread:
    """The route of the whole journey, to draw in small: see the module docstring."""

    def __init__(self, points, legs, total=None, font=None, colour=RED, dot=DOT):
        self.points = np.array(points, float)
        self.legs = {k: (float(a), float(b)) for k, (a, b) in legs.items()}
        self.total = float(total if total is not None else max(b for _, b in self.legs.values()))
        self.font = font or settings.FONTS["demi"][:2]
        self.colour, self.dot = colour, dot
        self.length = np.r_[0, np.cumsum(np.hypot(*np.diff(self.points, axis=0).T))]
        self._small = {}

    @classmethod
    def of_plan(cls, plan, **options):
        """The thread of a plan made by `terrain/journey_map.plan`: its points and the ends of its legs."""
        return cls(plan["pts"], {q["to"]: (q["s0"], q["s1"]) for q in plan["legs"]}, plan["legs"][-1]["s1"], **options)

    def box(self, h):
        """Return (x of the left edge, y of the top edge, pixels per unit, width in pixels) of the thread drawn `h` pixels high."""
        lo, hi = self.points.min(0), self.points.max(0)
        m = (hi[1] - lo[1]) * 0.07
        y0, y1 = lo[1] - m, hi[1] + m
        cx = (lo[0] + hi[0]) / 2
        wide = (y1 - y0) * 0.80
        k = h / (y1 - y0)
        return cx - wide / 2, y1, k, int(round(wide * k))

    def small(self, stage, h, part=1.0):
        """Return (colour layer, opacity) of the thread `h` pixels high, travelled up to `stage`, or to `part` of the leg that reaches it."""
        key = (stage, h, part)
        if key in self._small:
            return self._small[key]
        q = OVERSAMPLE
        x0, y1, k, w = self.box(h)
        P, ln = self.points, self.length
        a, b = self.legs.get(stage, (0.0, 0.0))
        s1 = (a + (b - a) * part) * ln[-1] / self.total if stage in self.legs else 0.0
        X = np.stack([(P[:, 0] - x0) * k * q, (y1 - P[:, 1]) * k * q], 1)
        n = int(np.searchsorted(ln, s1))

        def stroke(m, Y, width):
            cv2.polylines(m, [np.int32(Y * 8).reshape(-1, 1, 2)], False, 1.0, max(1, int(round(width * h / 150 * q))), cv2.LINE_AA, 3)

        whole, done = np.zeros((h * q, w * q), np.float32), np.zeros((h * q, w * q), np.float32)
        stroke(whole, X, 1.9)
        if n:
            stroke(done, X[: n + 1], 3.0)
        f = np.zeros((h * q, w * q, 3), np.float32)
        al = np.zeros((h * q, w * q), np.float32)
        shade = cv2.GaussianBlur(np.clip(whole + done, 0, 1), (0, 0), 2.2 * h / 150 * q)
        for m, c, o in ((np.clip(shade * 1.6, 0, 1), (0, 0, 0), 0.60), (whole, (255, 255, 255), 0.78), (done, self.colour, 1.0)):
            m = m * o
            f = f * (1 - m[..., None]) + np.float32(c) * m[..., None]
            al = al * (1 - m) + m
        p = X[min(n, len(X) - 1)]
        for r, c in ((6.2, (255, 255, 255)), (4.3, self.dot)):
            m = np.zeros_like(al)
            cv2.circle(m, (int(p[0] * 8), int(p[1] * 8)), int(r * h / 150 * q * 8), 1.0, -1, cv2.LINE_AA, 3)
            f = f * (1 - m[..., None]) + np.float32(c) * m[..., None]
            al = al * (1 - m) + m
        if len(self._small) > 200:
            self._small.clear()
        self._small[key] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(al, (w, h), interpolation=cv2.INTER_AREA)
        return self._small[key]


_SHADES = {}


def corner_shade(W, H):
    """Return the soft darkening of the bottom left corner of a W x H frame: a float array (rows, columns, 1), 1 = untouched."""
    if (W, H) not in _SHADES:
        X, Y = np.meshgrid(np.arange(int(W * 0.42), dtype=np.float32) / W, (np.arange(int(H * 0.46), dtype=np.float32) + H - int(H * 0.46)) / H)
        d = np.hypot(X / 0.40, (1.0 - Y) / 0.44)
        _SHADES[(W, H)] = (1 - 0.62 * (1 - _smoothstep(d, 0.25, 1.0)))[..., None].astype(np.float32)
    return _SHADES[(W, H)]


def _lay(o, f, al, x, y, w):
    h, wide = al.shape
    H, W = o.shape[:2]
    x, y = int(x), int(y)
    X1, Y1 = min(W, x + wide), min(H, y + h)
    z = o[y:Y1, x:X1].astype(np.float32)
    a = al[: Y1 - y, : X1 - x, None] * w
    o[y:Y1, x:X1] = np.clip(z * (1 - a) + f[: Y1 - y, : X1 - x] * w, 0, 255).astype(np.uint8)


def marker(image, thread, stage, place, day="", alpha=1.0, part=1.0, reached=1.0):
    """Return the frame with the marker of `stage` in its bottom left corner: the small thread, `place`, and `day` under it.

    `alpha`: opacity of the whole marker. `part` (0 to 1): how far the shot that travels the leg has gone; at 1 the
    dot is on the stage. `reached`: the part of the leg already travelled when that shot starts.
    """
    if alpha <= 0.01:
        return image
    H, W = image.shape[:2]
    m = corner_shade(W, H)
    o = image.copy()
    z = o[H - m.shape[0] :, : m.shape[1]]
    z[:] = (z.astype(np.float32) * (1 - alpha * (1 - m))).astype(np.uint8)
    h = int(round(0.25 * H))
    gone = 1.0 if part >= 1 else round(40 * (reached + (1 - reached) * float(_smoothstep(part, 0.0, 0.95)))) / 40
    f, al = thread.small(stage, h, gone)
    x, y = int(0.020 * W), int(H - 0.040 * H - h)
    _lay(o, f, al, x, y, alpha)
    tx = x + al.shape[1] + int(0.010 * W)
    z = o.astype(np.float32)
    y0 = y + h
    for text, size, colour, dy in ((place, 0.043, (255, 255, 255), 0.092), (day, 0.030, (236, 240, 244), 0.036)):
        if not text:
            continue
        a, shadow, mg = word(text, int(round(size * H)), thread.font)
        Y, X = int(y0 - dy * H - mg), int(tx - mg)
        Y1, X1 = min(H, Y + a.shape[0]), min(W, X + a.shape[1])
        q = z[Y:Y1, X:X1]
        A = np.clip(shadow[: Y1 - Y, : X1 - X] * 1.15, 0, 1)[..., None] * alpha
        q *= 1 - A
        A = a[: Y1 - Y, : X1 - X, None] * alpha
        q[:] = q * (1 - A) + np.float32(colour) * A
    return np.clip(z, 0, 255).astype(np.uint8)


def tag(stage, *shots, day=None, moving=(), skip=()):
    """Mark `shots` as the shots of `stage` and return them as a list (see the module docstring)."""
    days = list(day) if isinstance(day, (list, tuple)) else [day] * len(shots)
    if len(days) != len(shots):
        raise ValueError(f"stage {stage!r}: {len(days)} days for {len(shots)} shots")
    for i, p in enumerate(shots):
        p.stage = None if i in skip else stage
        p.day = days[i] or next((d for d in days[i:] if d), None) or next((d for d in days[:i][::-1] if d), None)
        p.moving = i in moving
    return list(shots)


def overlay(thread, places, reached=None):
    """Return the function for `engine.OVERLAY` that lays the marker of the current stage over every frame.

    `places`: {stage: the name written}. `reached`: {stage: part of its leg already travelled when the big map
    hands over to the shot that finishes the leg} (see `terrain/journey_map.ThreadMap.reached`); 1 by default.
    Only shots marked by `tag` get a marker.
    """
    reached = reached or {}

    def draw(o, L, T, t, W, H):
        i = max(0, bisect.bisect_right([p.t0 for p in L], t) - 1)
        stage = lambda p: getattr(p, "stage", None) if p is not None else None
        p = L[i]
        before, after = (L[i - 1] if i else None), (L[i + 1] if i + 1 < len(L) else None)
        k = stage(p)
        if not k:
            return o
        w = 1.0
        if stage(before) != k:
            w = min(w, _quintic((t - p.t0 + 0.05) / 0.5))
        if stage(after) != k:
            w = min(w, 1 - _quintic((t - (p.t1 - (after.dt if after else 0.5) * 0.55 - 0.25)) / 0.35))
        q = after if after is not None and stage(after) == k and after.tr != "cut" and t > after.t0 - 0.05 * after.dt else p
        part = (t - q.t0) / (q.t1 - q.t0) if getattr(q, "moving", False) else 1.0
        return marker(o, thread, k, places.get(k, ""), getattr(q, "day", None) or "", w, part, reached.get(k, 1.0))

    return draw
