"""The elevation profile of a walk, drawn over a darkened view: the line advances with the kilometres.

The walk is the trace of a region (`data/<region>/trace.json`, written by the terrain tools: days of [x, y, altitude]
points in metres, and named places). What is specific to one walk (the altitudes of the scale, the summit that
stays above, the names as they are written) is read from `elevation_profile.json`, in data/<region>/ (a filled-in
sample: examples/regions/):

    {"trace": "trace.json", "floor": 800, "span": 7300, "levels": [2000, 4000, 6000, 8000],
     "summit": {"label": "THE SUMMIT  8 091 m", "altitude": 8091}, "labels": {"NAME IN THE TRACE": "NAME WRITTEN"}}

Without that file the scale is taken from the trace itself and no summit is drawn.
"""

import functools
import json
import math

import cv2
import numpy as np

from atelier import project
from atelier.core.engine import smooth
from atelier.terrain import region as regions
from atelier.text import glyphs

SETTINGS = "elevation_profile.json"


@functools.lru_cache(4)
def section(trace):
    """The walk of the trace file: -> (distance in km at each point, altitude smoothed, {place: (km, altitude)})."""
    T = json.load(open(trace))
    P = np.array([p for j in T["days"] for p in j["trace"]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))] / 1000
    L = {}
    for n, (x, y, z) in T["places"].items():
        i = int(np.hypot(P[:, 0] - x, P[:, 1] - y).argmin())
        L[n] = (s[i], P[i, 2])
    return s, cv2.GaussianBlur(P[:, 2].astype(np.float32)[None], (0, 0), 2)[0], L


def scale(region):
    """The settings of the profile of a region, completed from its trace: trace (path), floor, span, levels, summit, labels."""
    return _scale(region, project.DATA)


@functools.lru_cache(4)
def _scale(region, data):
    d = dict(regions.settings(region, SETTINGS, data))
    d["trace"] = f"{data}/{region}/{d.get('trace', 'trace.json')}"
    summit = d.setdefault("summit", None)
    if "floor" not in d or "span" not in d or "levels" not in d:
        z = section(d["trace"])[1]
        d.setdefault("floor", math.floor(float(z.min()) / 100) * 100)
        d.setdefault("span", (summit["altitude"] if summit else float(z.max())) - d["floor"])
        step = 2000 if d["span"] > 4000 else 1000 if d["span"] > 2000 else 500
        d.setdefault("levels", list(range(int(math.ceil(d["floor"] / step + 0.01)) * step, int(d["floor"] + d["span"]) + 1, step)))
    d.setdefault("labels", {})
    return d


class ElevationProfile:
    """The elevation profile of the walk of `region`: the line advances, the summit stays far above.

    background = the view shown darkened behind; duration = seconds of the shot; names = [(place of the trace, dy)], each name
    written dy (fraction of the height) above its point when the line reaches it.
    """

    region = None  # by default the current region (ATELIER_REGION)
    line = (40, 40, 235)  # BGR
    ground = (225, 222, 215)
    figures = (70, 80, 255)
    font = glyphs.DIN

    def __init__(s, background, duration, names, region=None):
        s.background, s.duration, s.names = background, duration, names
        s.region = region or s.region or regions.current()

    def base(s, W, H):
        return None

    def place_name(s, n, labels):
        """a place name as it is written"""
        n = n.upper()
        for old, new in labels.items():
            n = n.replace(old, new)
        return n

    def image(s, t, d, W, H, under=None):
        o = s.background.image(t, d, W, H)
        o = cv2.convertScaleAbs(o, alpha=0.42)
        c = scale(s.region)
        dk, z, L = section(c["trace"])
        floor, span = c["floor"], c["span"]
        X = lambda k: (0.06 + 0.88 * k / dk[-1]) * W  # noqa: E731
        Y = lambda a: (0.90 - 0.72 * (a - floor) / span) * H  # noqa: E731
        u = smooth((t - 0.3) / (s.duration - 1.8))
        km = u * dk[-1]
        i = int(np.searchsorted(dk, km))
        a0 = smooth(t / 0.5)
        for al in c["levels"]:
            row = o[int(Y(al))]
            row[int(0.06 * W) : int(0.94 * W)] = (row[int(0.06 * W) : int(0.94 * W)] * 0.7 + 60).astype(np.uint8)
            o = glyphs.shadowed(o, f"{al:,}".replace(",", " "), 0.055, Y(al) / H - 0.018, 0.03, (200, 200, 200), a0, "r", s.font)
        if i > 2:
            pts = np.stack([X(dk[:i]), Y(z[:i])], 1)
            po = np.int32(np.r_[pts, [[pts[-1, 0], Y(floor)], [pts[0, 0], Y(floor)]]])
            m = o.copy()
            cv2.fillPoly(m, [po], s.ground, cv2.LINE_AA)
            o = cv2.addWeighted(m, 0.80, o, 0.20, 0)
            cv2.polylines(o, [np.int32(pts * 16)], False, s.line, max(2, round(H / 170)), cv2.LINE_AA, 4)
            cv2.circle(o, tuple(int(v) for v in pts[-1]), round(H / 80), s.line, -1, cv2.LINE_AA)
        for n, dy in s.names:
            k, a = L[n]
            e = smooth((km - k) / 1.5)
            if e > 0:
                x, y = X(k), Y(a)
                cv2.line(o, (int(x), int(y - 0.012 * H)), (int(x), int(y - dy * H + 0.045 * H)), (255, 255, 255), max(1, H // 700), cv2.LINE_AA)
                o = glyphs.shadowed(o, s.place_name(n, c["labels"]), x / W, y / H - dy, 0.046, (255, 255, 255), e, "c", s.font)
        if c["summit"]:
            ys = int(Y(c["summit"]["altitude"]))
            o[ys - max(1, H // 500) : ys + max(1, H // 500), int(0.06 * W) : int(0.06 * W + 0.88 * W * a0)] = s.line
            o = glyphs.shadowed(o, c["summit"]["label"], 0.065, ys / H + 0.012, 0.055, s.figures, a0, font=s.font)
        o = glyphs.shadowed(o, f"{km:.0f} km", 0.94, 0.22, 0.13, s.figures, a0, "r", s.font)
        return o
