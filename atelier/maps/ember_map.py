"""A country seen at night, drawn in ember colours on its real relief; the route is a lava flow that advances from stage to stage and cools behind itself.

    Route(stages, detours)                     the journey: stages = [(name, lat, lon, altitude text or None), …] in order;
                                               detours = {i: [(lat, lon), …]}: points passed between stage i and the next (a ferry, a coast)
    EmberMap(route, start, end, framings, tiles, …)    the view: the flow goes from stage `start` to stage `end`
    background(c, W, H, tiles, top)            the map alone for a framing c = (lat, lon, width in km)
    relief(la, lo, tiles)                      altitude in metres at the points (la, lo)

The relief is read from Copernicus GLO-30 tiles (one GeoTIFF per degree, see docs/data.md) in the folder `tiles`; a
missing tile is sea. Lakes and sea are what is low and perfectly flat. The only texts are the names of the stages and
their true altitudes.
"""

import functools
import math
import os

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.grading import fire_colours
from atelier.terrain.elevation import tile_name
from atelier.text import glyphs

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # the elevation tiles carry tags that every read reports
except Exception:
    pass

KM_LAT, KM_LON = 110.574, 111.32  # kilometres per degree of latitude, and of longitude at the equator


@functools.lru_cache(12)
def _tile(tiles, la, lo):
    f = f"{tiles}/{tile_name(la, lo)}"
    return cv2.imread(f, cv2.IMREAD_UNCHANGED) if os.path.exists(f) else None


def relief(la, lo, tiles):
    """Altitude in metres at the points (la, lo), two arrays of the same shape; the sea and missing tiles are 0."""
    h = np.zeros(la.shape, np.float32)
    for tla in range(int(math.floor(la.min())), int(math.floor(la.max())) + 1):
        for tlo in range(int(math.floor(lo.min())), int(math.floor(lo.max())) + 1):
            t = _tile(tiles, tla, tlo)
            if t is None:
                continue
            m = (la >= tla) & (la < tla + 1) & (lo >= tlo) & (lo < tlo + 1)
            if not m.any():
                continue
            mx, my = ((lo - tlo) * t.shape[1] - 0.5).astype(np.float32), ((tla + 1 - la) * t.shape[0] - 0.5).astype(np.float32)
            v = cv2.remap(t, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            h[m] = v[m]
    return h


def frame(c, W, H):
    """c = (lat, lon, width in km) -> latitude and longitude of each pixel, and kilometres per pixel."""
    la0, lo0, w = c
    k = w / W
    x = (np.arange(W, dtype=np.float32) - W / 2) * k
    y = (H / 2 - np.arange(H, dtype=np.float32)) * k
    X, Y = np.meshgrid(x, y)
    return la0 + Y / KM_LAT, lo0 + X / (KM_LON * math.cos(math.radians(la0))), k


def to_xy(la, lo, c, W, H):
    """Pixel of the point (la, lo) in the framing c."""
    la0, lo0, w = c
    k = w / W
    return (lo - lo0) * KM_LON * math.cos(math.radians(la0)) / k + W / 2, H / 2 - (la - la0) * KM_LAT / k


def background(c, W, H, tiles, top=None, water_below=46):
    """The ember map for the framing c -> (image, float; mask of the water).

    top = the altitude (m) drawn as live lava (default: the highest summit in view, 600 m at least); water_below = lakes
    and sea are looked for under this altitude.
    """
    la, lo, k = frame(c, W, H)
    h = relief(la, lo, tiles)
    s = max(1.0, 0.06 / k)
    hs = cv2.GaussianBlur(h, (0, 0), s) if s > 1.2 else h
    gy, gx = np.gradient(hs, k * 1000)
    om = np.clip(0.62 + (-gx * 0.75 + gy * 0.65) * 1.5, 0.12, 1.22)
    pe = np.hypot(gx, gy)
    water = (h < water_below) & (cv2.GaussianBlur(pe, (0, 0), 2) < 0.0025)  # low and perfectly flat
    top = top or max(600.0, float(np.percentile(h, 99.97)))
    a = np.clip(h / top, 0, 1) ** 0.62
    a = np.clip(a * 0.92 + np.clip(pe * 1.6, 0, 0.25), 0, 1)
    o = fire_colours.EMBER[(a * 1023).astype(np.int32)] * om[..., None]
    o += np.float32((30, 12, 16)) * np.clip(pe * 5, 0, 1)[..., None] * 0.5  # a thread of light on the slopes, to read the relief in the dark
    e = cv2.GaussianBlur(water.astype(np.float32), (0, 0), max(1.0, 0.25 / k))
    o = o * (1 - e[..., None]) + np.float32((26, 12, 6)) * e[..., None]
    shore = np.clip(1 - np.abs(e - 0.5) * 2.4, 0, 1) ** 2
    o += np.float32((60, 46, 110)) * shore[..., None] * 0.35  # the shore: a warm edging
    return o, water


@functools.lru_cache(3)
def _background(c, W, H, tiles, top):
    return background(c, W, H, tiles, top)


def _spline(P, n=24):
    P = np.array(P, float)
    Q = np.vstack([P[0], P, P[-1]])
    o = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        for u in np.linspace(0, 1, n, endpoint=False):
            o.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u**3))
    o.append(P[-1])
    return np.array(o)


class Route:
    """stages = [(name, lat, lon, altitude text or None), …]; detours = {i: [(lat, lon), …]} between stage i and the next.

    km_lon = kilometres per degree of longitude used to measure the route (default: at the mean latitude of the stages).
    """

    def __init__(s, stages, detours=None, km_lon=None):
        s.stages, s.detours = list(stages), detours or {}
        s.km_lon = km_lon or KM_LON * math.cos(math.radians(sum(e[1] for e in s.stages) / len(s.stages)))

    @functools.cached_property
    def trace(s):
        """The whole line (lat, lon), the distance along it of each of its points (0 to 1), and that of each stage."""
        P = []
        ie = []
        for i, e in enumerate(s.stages):
            ie.append(len(P))
            P.append((e[1], e[2]))
            P += list(s.detours.get(i, []))
        S = _spline(P, 30)
        d = np.r_[0, np.cumsum(np.hypot(np.diff(S[:, 0]) * KM_LAT, np.diff(S[:, 1]) * s.km_lon))]
        return S, d / d[-1], [d[k * 30] / d[-1] for k in ie]


def lava_flow(o, route, c, u, t, W, H, names=(), al=1.0, font=glyphs.DIN):
    """Draw the flow up to the share u of the route (0 to 1) on the map o (float) of the framing c; -> the frame (uint8).

    Behind the front a dark red crust with a thread still orange, at the front white and yellow with a halo that pulses
    with the time t; the rest of the route in pale dashes. names = [(stage index, opacity), …]: the stages written.
    """
    S, d, ue = route.trace
    x, y = to_xy(S[:, 0], S[:, 1], c, W, H)
    P = np.stack([x, y], 1)
    n = int(np.searchsorted(d, u))
    q = (u - d[n - 1]) / max(1e-9, d[n] - d[n - 1]) if 0 < n < len(d) else 0.0
    fr = P[n - 1] + (P[n] - P[n - 1]) * q if 0 < n < len(d) else P[min(n, len(P) - 1)]
    e = max(1.5, W / 420)
    L = np.zeros((H, W), np.float32)
    C = np.zeros((H, W), np.float32)
    done = np.vstack([P[:n], fr]) if n > 0 else P[:1]
    if len(done) > 1:
        cv2.polylines(C, [np.int32(done * 8)], False, 1.0, int(e * 2.2), cv2.LINE_AA, 3)
    k0 = max(0, n - 45)
    warm = np.vstack([P[k0:n], fr]) if n > 0 else P[:1]  # the last kilometres are still liquid
    for j in range(len(warm) - 1):
        cv2.line(L, tuple(np.int32(warm[j] * 8)), tuple(np.int32(warm[j + 1] * 8)), float(((j + 1) / len(warm)) ** 1.6), int(e * 1.6), cv2.LINE_AA, 3)
    cv2.circle(L, tuple(np.int32(fr * 8)), int(e * 2.4 * 8), 1.0, -1, cv2.LINE_AA, 3)
    V = np.zeros((H, W), np.float32)
    for j in range(n + 3, len(P) - 3, 6):  # still to come: pale dashes
        cv2.line(V, tuple(np.int32(P[j] * 8)), tuple(np.int32(P[min(len(P) - 1, j + 3)] * 8)), 1.0, max(1, int(e * 0.8)), cv2.LINE_AA, 3)
    o += np.float32((70, 95, 150)) * V[..., None] * 0.55 * al
    r = np.random.default_rng(7).random((max(2, H // 6), max(2, W // 6))).astype(np.float32)
    r = cv2.resize(r, (W, H), interpolation=cv2.INTER_CUBIC)
    cracks = 0.55 + 0.45 * np.clip((r - 0.35) * 3, 0, 1)  # the crust: cooled lava is not even
    Cc = C * cracks
    o = o * (1 - np.clip(C, 0, 1)[..., None] * 0.9) + np.float32((16, 40, 190)) * Cc[..., None] * al
    Ci = np.zeros((H, W), np.float32)
    if len(done) > 1:
        cv2.polylines(Ci, [np.int32(done * 8)], False, 1.0, max(1, int(e * 0.7)), cv2.LINE_AA, 3)
    o += np.float32((30, 120, 235)) * (Ci * (0.5 + 0.5 * cracks))[..., None] * al
    g1 = cv2.GaussianBlur(L, (0, 0), e * 1.2)
    g2 = cv2.GaussianBlur(L, (0, 0), e * 7)
    g3 = cv2.GaussianBlur(L, (0, 0), e * 26)
    pu = 1 + 0.10 * math.sin(t * 5.1) + 0.06 * math.sin(t * 8.3)
    white, orange, halo = np.float32((120, 225, 255)), np.float32((20, 110, 255)), np.float32((8, 34, 120))
    o += (white * np.clip(g1 * 1.6, 0, 1)[..., None] + orange * (g2 * 1.9)[..., None] + halo * (g3 * 2.6 * pu)[..., None]) * al
    o = np.clip(o, 0, 255).astype(np.uint8)
    T = 0.058
    for i, a_ in names:
        name, la, lo, alt = route.stages[i][:4]
        X, Y = to_xy(la, lo, c, W, H)
        if not (0 < X < W and 0 < Y < H) or a_ <= 0.01:
            continue
        cv2.circle(o, (int(X), int(Y)), int(e * 3.2), (235, 240, 255), max(1, int(e * 0.5)), cv2.LINE_AA)
        right = X > W * 0.72
        w = glyphs.word_mask(name, font, glyphs.size(T, H), 0.32).shape[1] / W
        x0 = X / W - w - 0.014 if right else X / W + 0.014
        y0 = min(0.90 - T * (1.6 if alt else 0.8), max(0.06, Y / H - T * 0.55))
        o = glyphs.shadowed(o, name, x0, y0, T, (240, 244, 255), a_, "l", font, 0.32)
        if alt:
            o = glyphs.shadowed(o, alt, x0, y0 + T * 1.1, T * 0.78, (96, 190, 255), a_, "l", font, 0.32)
    return o


class EmberMap:
    """The ember map: the flow advances from stage `start` to stage `end` of the route while the camera crosses `framings`.

    framings = [(lat, lon, width in km), …] crossed during the shot; tiles = folder of the elevation tiles; names =
    indices of the stages written (default: start and end); top: see `background`; waiting, arrival = the part of the
    shot (0 to 1) during which the flow moves.
    """

    def __init__(s, route, start, end, framings, tiles, names=None, top=None, waiting=0.12, arrival=0.86):
        s.route, s.start, s.end, s.c, s.tiles, s.names, s.top, s.at, s.ar = route, start, end, [tuple(c) for c in framings], tiles, names, top, waiting, arrival

    def base(s, W, H):
        return None

    def camera(s, u):
        C = np.array(s.c, float)
        if len(C) == 1:
            return tuple(C[0])
        x = u * (len(C) - 1)
        i = min(len(C) - 2, int(x))
        f = smooth(x - i)
        la, lo = C[i, :2] * (1 - f) + C[i + 1, :2] * f
        w = math.exp(math.log(C[i, 2]) * (1 - f) + math.log(C[i + 1, 2]) * f)
        return la, lo, w

    def image(s, t, d, W, H, under=None):
        u = min(1.0, max(0.0, t / d))
        c = s.camera(smooth(u))
        k = 2 if W > 2600 else 1  # in 4K the relief is computed at half size then enlarged: it is already finer than the data
        w, h = W // k, H // k
        f, _ = _background(tuple(round(float(x), 5) for x in c), w, h, s.tiles, s.top)
        _, _, ue = s.route.trace
        v = smooth((u - s.at) / (s.ar - s.at))
        pr = ue[s.start] + (ue[s.end] - ue[s.start]) * v
        o = f if k == 1 else cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)
        nm = s.names if s.names is not None else [s.start, s.end]
        return lava_flow(o.copy(), s.route, c, pr, t, W, H, [(i, 1.0 if i != s.end or s.end == s.start else smooth((v - 0.82) / 0.16)) for i in nm])
