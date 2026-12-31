"""A route map engraved in a stone slab: relief of the mountains, rivers carved and painted, names cut in the stone, the route as a line of paint.

The slab is drawn once, three times the size of the screen; the camera glides over it through keyframes
(`map_camera.glide`) and the painted line goes from stop to stop at a steady speed.

The map itself (frame, places, route, rivers, lakes, mountains, captions, title) is data: `load(file)` reads it from a JSON
file; the default is the sample `examples/maps/engraved_cappadocia.json`:

    {"title": "…", "frame": {"lat0": south, "lat1": north, "lon_mid": the meridian in the middle, "squeeze": width of a degree
     of longitude in degrees of latitude}, "places": {name: [lat, lon, side of the name: r, l, b or t]}, "route": [names],
     "rivers": [[[lat, lon], …]], "river_widths": [pixels at 2160 lines], "lakes": [[lat, lon, radius]],
     "mounts": [[lat, lon, width in degrees, height]], "captions": [[text, lat, lon, size]]}

The stone is the look's: the theme that subclasses `EngravedMap` gives

    stone(h, w, seed, grain)                 the slab, a real-valued colour image
    noise(h, w, cell, seed)                  a noise field around 0
    carve(image, mask, angle, depth, …)      the image with the mask cut into it (background, shade, lum: floor, shadow, light)
    lettering(W, H, text, x, y, size, font, spacing, centre=…)   the mask of a text
    upper(text)                              capitals, in the language of the place names
    WATER, PAINT                             the colours of the painted water and of the route (BGR, float32)
    fonts                                    the fonts of the names and of the captions

Shared map code used: `projection.Equirectangular(squeeze=…)` and `View`, `map_camera.glide` and `clamp_centre`. Kept
local because the shared functions do not give the same pixels: the relief (a sum of Gaussian bumps lit from the top
left, with its own clips; `shading.hillshade` has the opposite sign and other clips), the line (drawn leg by leg on a
real-valued mask; `route_line.cut` measures the legs with another rounding) and the matrix of the reduced slabs.
"""

import json

import cv2
import numpy as np

from atelier import paths
from atelier.core.engine import text_width, smooth
from atelier.maps import map_camera
from atelier.maps.projection import Equirectangular, View

SAMPLE = paths.ROOT + "/examples/maps/engraved_cappadocia.json"
SCALE = 3  # the slab is drawn this many times the size of the screen: zoom 1 shows it whole, zoom 3 pixel for pixel


def load(file=SAMPLE):
    """The map described by a JSON file, as a dict: places {name: (lat, lon, side)}, route [names], rivers [[(lat, lon)]], mounts [(lat, lon, width, height)]…"""
    d = json.load(open(file, encoding="utf-8"))
    return dict(
        title=d.get("title", ""),
        frame=dict(d["frame"]),
        places={n: tuple(v) for n, v in d["places"].items()},
        route=list(d.get("route", d["places"])),
        rivers=[[tuple(p) for p in r] for r in d.get("rivers", [])],
        river_widths=list(d.get("river_widths", [13, 8])),
        lakes=[tuple(k) for k in d.get("lakes", [])],
        mounts=[tuple(m) for m in d.get("mounts", [])],
        captions=[tuple(c) for c in d.get("captions", [])],
    )


def projection(frame, Wc, Hc):
    """The projection of a slab Wc x Hc: the latitudes of `frame` fill its height, its middle meridian is in the middle."""
    return Equirectangular(frame["lat1"], frame["lon_mid"], Hc / (frame["lat1"] - frame["lat0"]), Wc / 2, 0, squeeze=frame["squeeze"])


def xy(frame, lat, lon, Wc, Hc):
    """(lat, lon) -> (x, y) on the slab, plain numbers"""
    x, y = projection(frame, Wc, Hc)([lat], [lon])[0]
    return float(x), float(y)


class EngravedMap:
    """The route map is an engraved slab: the camera slowly moves closer, the line of paint goes from stop to stop.

    stages = (first, last) stops of the route drawn during the shot (those before `first` are already painted);
    views = [(u, lat, lon, zoom)], u from 0 to 1 in the shot, zoom 1 = the whole slab, 3 = closest;
    trace = (start, end) of the drawing of the line, as fractions of the shot; chart = the map (see `load`), the sample by default.
    """

    chart = None  # the map shown when `chart` is not given; None: the sample, loaded on first use
    fonts = ("lum", "ital")  # names and title; captions (names of fonts of the engine: a look may add its own)
    WATER = np.array((170, 120, 60), np.float32)
    PAINT = np.array((44, 52, 150), np.float32)
    stone = noise = carve = lettering = None
    upper = staticmethod(str.upper)
    _slabs = {}

    def __init__(s, stages=(0, 3), views=((0, 38.44, 34.62, 1.0), (1, 38.30, 34.40, 2.6)), trace=(0.25, 0.9), chart=None):
        s.et, s.views, s.trace = stages, views, trace
        if chart is not None:
            s.chart = chart

    def map(s):
        """the map this view shows"""
        if s.chart is None:
            type(s).chart = load()
        return s.chart

    def engrave(s, W, H):
        """the slab, three times the size of the screen, and its two reductions (half, and the size of the screen)"""
        C = s.map()
        frame = C["frame"]
        Wc, Hc = W * SCALE, H * SCALE
        at = lambda la, lo: xy(frame, la, lo, Wc, Hc)  # noqa: E731
        q = Hc / 2160
        p = s.stone(Hc, Wc, 23, q * 3).copy() * 1.03
        y, x = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        deg = Hc / (frame["lat1"] - frame["lat0"])
        hg = np.zeros((Hc, Wc), np.float32)
        for la, lo, lg, ht in C["mounts"]:
            mx, my = at(la, lo)
            hg += ht * np.exp(-((x - mx) ** 2 + (y - my) ** 2) / (2 * (lg * deg) ** 2))
        hg += 0.05 * (s.noise(Hc, Wc, int(120 * q), 41) + 0.5 * s.noise(Hc, Wc, int(40 * q), 42))
        gx = cv2.Sobel(hg, cv2.CV_32F, 1, 0, ksize=5) * (60 * q)
        gy = cv2.Sobel(hg, cv2.CV_32F, 0, 1, ksize=5) * (60 * q)
        p *= np.clip(1 + 0.55 * (gx + gy) * 0.5 / 16, 0.62, 1.30)[..., None]  # light at the top left
        water = lambda p, m: p * (1 - 0.62 * m[..., None]) + s.WATER * 1.15 * 0.62 * m[..., None]  # noqa: E731
        fl = np.zeros((Hc, Wc), np.float32)
        widths = C["river_widths"]
        for i, F in enumerate(C["rivers"]):
            pts = np.int32([[c * 16 for c in at(la, lo)] for la, lo in F])
            cv2.polylines(fl, [pts], False, 1.0, int(widths[min(i, len(widths) - 1)] * q), cv2.LINE_AA, 4)
        fl = cv2.GaussianBlur(fl, (0, 0), 1.5 * q)
        p = water(s.carve(p, fl, -2.3, 4 * q, background=0.80, shade=0.6, lum=0.3), fl)
        for la, lo, radius in C["lakes"]:
            lake = np.zeros((Hc, Wc), np.float32)
            cv2.circle(lake, tuple(int(c) for c in at(la, lo)), int(radius * q), 1.0, -1, cv2.LINE_AA)
            p = water(s.carve(p, lake, -2.3, 4 * q, background=0.8, shade=0.6, lum=0.3), lake)
        c = np.zeros((Hc, Wc), np.float32)
        T = 0.0185

        def word(c, txt, X, Y, side, T, font, spacing=0.06):
            lw = text_width(txt, font, T, spacing) * Hc
            if side == "r":
                X0, Y0 = X + 22 * q, Y + T * Hc * 0.30
            elif side == "l":
                X0, Y0 = X - 22 * q - lw, Y + T * Hc * 0.30
            elif side == "b":
                X0, Y0 = X - lw / 2, Y + T * Hc * 1.25
            else:
                X0, Y0 = X - lw / 2, Y - T * Hc * 0.55
            return np.maximum(c, s.lettering(Wc, Hc, txt, X0 / Wc, Y0 / Hc, T, font, spacing, centre=False))

        for n, (la, lo, side) in C["places"].items():
            X, Y = at(la, lo)
            c = word(c, s.upper(n), X, Y, side, T, s.fonts[0])
            cv2.circle(c, (int(X), int(Y)), int(9 * q), 1.0, int(3 * q), cv2.LINE_AA)
        for txt, la, lo, T2 in C["captions"]:
            X, Y = at(la, lo)
            c = word(c, txt, X, Y, "b", T2, s.fonts[1], 0.0)
        p = s.carve(p, c, -2.3, 2.6 * q, background=0.30, shade=0.8, lum=0.45)
        if C["title"]:
            big = s.lettering(Wc, Hc, C["title"], 0.5, 0.50, 0.085, s.fonts[0], 0.30)
            p = s.carve(p, big * 0.5, -2.3, 3 * q, background=0.72, shade=0.5, lum=0.3)
        p = np.clip(p, 0, 255).astype(np.uint8)
        return p, cv2.resize(p, (Wc // 2, Hc // 2), interpolation=cv2.INTER_AREA), cv2.resize(p, (W, H), interpolation=cv2.INTER_AREA)

    def slab(s, W, H):
        """`engrave(W, H)`, kept for the last two sizes asked for of each map"""
        key = (type(s), id(s.map()), W, H)
        if key in s._slabs:
            s._slabs[key] = s._slabs.pop(key)
        else:
            s._slabs[key] = s.engrave(W, H)
            while len(s._slabs) > 2:
                s._slabs.pop(next(iter(s._slabs)))
        return s._slabs[key]

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        P3, P2, P1 = s.slab(W, H)
        C = s.map()
        Wc, Hc = W * SCALE, H * SCALE
        u = min(1.0, t / max(d, 0.1))
        la, lo, z = map_camera.glide(s.views, u, smooth)
        cx, cy = xy(C["frame"], la, lo, Wc, Hc)
        k = z / SCALE  # scale slab -> screen
        cx, cy = map_camera.clamp_centre(cx, cy, k, Wc, Hc, W, H)
        src, ks = (P3, 1.0) if k > 0.62 else ((P2, 2.0) if k > 0.40 else (P1, 3.0))  # the reduction nearest to the size shown
        M = np.float32([[k * ks, 0, W / 2 - cx * k], [0, k * ks, H / 2 - cy * k]])
        o = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pts = [np.array(xy(C["frame"], *C["places"][n][:2], Wc, Hc)) for n in C["route"]]
        ec = View((cx, cy), k, W, H)
        sub = lambda p: tuple(np.int32(ec(p) * 16))  # noqa: E731
        m = np.zeros((H, W), np.float32)
        ep = max(2, int(round(H / 720 * 4.5 * (0.6 + 0.4 * z / 3) * 1.6)))
        for j in range(s.et[0]):  # what has already been traveled
            cv2.line(m, sub(pts[j]), sub(pts[j + 1]), 1.0, ep, cv2.LINE_AA, 4)
        nb = s.et[1] - s.et[0]
        av = smooth((u - s.trace[0]) / (s.trace[1] - s.trace[0])) * nb if nb else 0
        L = [np.linalg.norm(pts[s.et[0] + j + 1] - pts[s.et[0] + j]) for j in range(nb)]
        tot = sum(L) * (av / nb if nb else 0)  # moves at constant speed along the line
        done = s.et[0]
        for j in range(nb):
            a, b = pts[s.et[0] + j], pts[s.et[0] + j + 1]
            g = min(1.0, tot / L[j]) if tot > 0 else 0
            tot -= L[j]
            if g <= 0:
                break
            cv2.line(m, sub(a), sub(a + (b - a) * g), 1.0, ep, cv2.LINE_AA, 4)
            if g >= 1:
                done = s.et[0] + j + 1
        for j in range(0, done + 1):
            cv2.circle(m, sub(pts[j]), int(H / 720 * 7 * (0.5 + 0.5 * z / 3) * 16), 1.0, -1, cv2.LINE_AA, 4)
        m *= np.clip(0.86 + 1.2 * s.noise(H, W, max(2, H // 200), 51), 0.45, 1.0)  # paint laid on the stone, a little worn
        o = o.astype(np.float32)
        o = o * (1 - 0.88 * m[..., None]) + s.PAINT * 1.05 * 0.88 * m[..., None]
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        o *= np.clip(1.12 - np.hypot((x - W * 0.35) / W, (y - H * 0.3) / H) * 0.42, 0.7, 1.1)[..., None]  # raking light coming from the top left
        return np.clip(o, 0, 255).astype(np.uint8)
