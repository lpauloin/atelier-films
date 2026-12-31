"""Old sea chart: real coastline, a red track pulled by an animated figure (a cart on land, a longship at sea, a sledge on the ice).

`SeaMap` is a view, to put in a shot of the montage; the trip is set once with `configure`, before `film()`.

    from atelier import project
    from atelier.core.montage import Chapter, P
    from atelier.themes.dark_epic import *   # or any other theme
    from atelier.maps import sea_chart

    sea_chart.configure(
        places={"Paris": (48.86, 2.35), "Copenhagen": (55.68, 12.57), "Tromsø": (69.65, 18.96), "Longyearbyen": (78.22, 15.63), "the camp": (78.55, 14.40)},
        overlays=[("Tromsø", "IMG_0412")],  # photos of the film shown over the map when the track reaches a place
        center=(70.0, 15.0),  # centre of the projection: roughly the middle of the trip
        kraken=(67.5, -1.0, 800.0),  # the monster engraved in the sea: latitude, longitude, width in km; None for no monster
        title="The northern route",  # written at the top left during the first half of the shot
    )

    def film():
        return [Chapter("the route", "MUSIC", 0, [P(sea_chart.SeaMap(), 24)])]

The trip can also be a file: the same keys in `sea_chart.json`, in the film folder, are read when `configure` was
not called. Without either, the map shows the sample trip `examples/maps/northern_route.json` (from Paris to
Spitsbergen, with French names). Several trips in one film: `SeaMap(trip=sea_chart.Trip(places, …))`.

What happens during the shot: a close view of the first place, then the camera moves back and follows the tip of
the track; at the last place but one it moves in, and the last leg (the arrival: a camp, a hut) is drawn on its
own. Names appear when the track passes. So at least three places are needed, in the order of the trip.

The figure changes with the terrain under the track: a cart on land, a longship at sea, a sledge on the land north
of 74° N. A strait or an island shorter than 320 km does not change the figure.

The look: two colours, a way of writing a word and a final colour grade. By default (`engraved_look`): pale capitals
that come letter by letter, ice-blue ornaments and a storm grade. For another one,
`SeaMap(look=sea_chart.Look(pale, ice, write, grade))`. This module loads no theme and leaves the format of the film
alone: with black bars (`engine.BANDS`) the chart is framed for the visible band, otherwise for the whole frame.

Limits:
- only the coastline north of 38° N, between 20° W and 50° E, is drawn: this is a map of Europe and the North
  Atlantic. For another country: `light_map.LightMap` or `itinerary.RouteMap`.

Data, in `data/` (can be moved with `ATELIER_DATA`):
- `coastlines/ne_10m_land.shp`: the Natural Earth "10m land" coastline (see `coastlines`);
- `figures/cart.png`, `black_longship.png`, `sled.png`, `kraken.png`: black silhouettes on a white background;
- `figures/<name>/0001.png` … `0036.png` (optional): the animated loop of the figure, rendered by Blender from the
  silhouette (see `figures`). Without it, the silhouette is animated here, more simply.
A missing figure is replaced by a plain dot at the tip of the track.
"""

import functools
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from atelier import paths
from atelier.core import engine
from atelier.core.engine import smooth
from atelier.core.photos import FILES, _noise, paste, photo, view
from atelier.grading import looks
from atelier.maps import coastlines, map_labels, markers, route_line as route
from atelier.maps.figures import FIGURES_DIR, silhouette
from atelier.maps.projection import EARTH_RADIUS, AzimuthalEquidistant, View  # noqa: F401

FILM_TRIP = "sea_chart.json"  # in the film folder: the trip, when `configure` is not called
SAMPLE_TRIP = paths.ROOT + "/examples/maps/northern_route.json"  # the trip shown when the film gives none

# ---------- what the chart covers: Europe and the North Atlantic
ZONE = (38.0, math.inf, -20.0, 50.0)  # latitudes, longitudes: the land drawn
ZONE_NEAR = (34.0, math.inf, -30.0, 65.0)  # a piece of land needs at least 4 points in there
PARALLELS, MERIDIANS = range(40, 86, 5), range(-40, 81, 10)  # the graticule, in degrees
ICE_LATITUDE = 74  # north of it, land is ice: travel by sledge
SHORT_RUN = 320.0  # km: below this, a strait or an island does not change the figure
POSES_PER_SECOND, LOOP_FRAMES = 12, 36  # figures move like a cartoon

# ---------- colours (blue, green, red)
SEA, LAND = (70, 56, 44), (196, 190, 180)
RIPPLE = (120, 110, 100)  # pale lines in the water along the coast
SHORELINE = (40, 32, 26)
GRID = (170, 150, 130)  # meridians and parallels
ENGRAVING = (214, 208, 198)  # the kraken
RED, DARK_RED = (58, 74, 214), (20, 24, 60)  # the track and its edge
WHITE = (255, 255, 255)
NAME_HALO = (22, 16, 12)
FIGURE_INK, FIGURE_EDGE, FIGURE_SHADOW = (26, 20, 16), (236, 232, 226), (20, 16, 12)
PLACE_OUTLINE = (30, 24, 20)  # ring around the dots of the places

# ---------- sizes, as fractions of the image height
NAME_SIZE = 0.066
TITLE_SIZE = 0.050
FIGURE_HEIGHT = {"cart": 0.125, "longship": 0.150, "sled": 0.120}
TRACK_WIDTH = 0.0042
PLACE_RADIUS = 0.007

# ---------- camera: width of map that is visible, in km
WIDE_VIEW, ARRIVAL_VIEW = 1050.0, 230.0


# ---------- the look, borrowed from a theme


class Look:
    """What the chart takes from a theme.

    `pale`, `ice`: two colours (blue, green, red) for the dots of the places and the compass rose;
    `write(image, text, x, y, size, font, t, remaining, spacing=…, step=…, shadow=…)`: writes a word and returns the image
    (positions and size as fractions of the image, `t` seconds since it appeared, `remaining` before it goes);
    `grade(image, strength)`: the final colour grade, returns the image.
    """

    def __init__(self, pale, ice, write, grade):
        self.pale, self.ice, self.write, self.grade = pale, ice, write, grade


PALE = (232, 236, 240)  # blue, green, red: the dots of the places, the lettering
ICE = (226, 196, 150)  # the compass rose


def engraved_look():
    """Return the look the chart was drawn with: pale engraved capitals written letter by letter, ice-blue ornaments, a storm grade."""
    from atelier.text import captions

    return Look(PALE, ICE, captions.writer("lum", 0.06, PALE, 0.04, shadow=0.5), looks.storm)


# ---------- the trip


class Trip:
    """A trip on the chart: its places in order, the photos shown over the map, the centre of the projection, the sea monster, the title.

    `places`: {name: (latitude, longitude)}, at least three; `overlays`: [(place, photo of the film), …];
    `center`: (latitude, longitude), by default the middle of the places; `kraken`: (latitude, longitude, width in km) or None.
    The path, the terrain under it and the pace of the journey are computed once, when first needed.
    """

    def __init__(self, places, overlays=(), center=None, kraken=None, title=""):
        if len(places) < 3:
            raise ValueError("the map needs at least three places: the start, a stage, the arrival")
        self.places = {n: (p[0], p[1]) for n, p in dict(places).items()}
        self.overlays = [tuple(x) for x in overlays]
        la, lo = [p[0] for p in self.places.values()], [p[1] for p in self.places.values()]
        self.center = (center[0], center[1]) if center else ((min(la) + max(la)) / 2, (min(lo) + max(lo)) / 2)
        self.kraken = tuple(kraken) if kraken else None
        self.title = title
        self.project = AzimuthalEquidistant(*self.center)  # (latitudes, longitudes) -> (x, y) in km, north at the top

    @classmethod
    def read(cls, path):
        """Return the trip described by a JSON file: {"places": {name: [lat, lon]}, "overlays", "center", "kraken", "title"}."""
        try:
            d = json.load(open(path, encoding="utf-8"))
            return cls(d["places"], d.get("overlays") or (), d.get("center"), d.get("kraken"), d.get("title", ""))
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise ValueError(f"{path}: unreadable trip ({e}); the keys are those of sea_chart.configure") from None

    def place(self, n):
        """Return the place n, in km in the projection."""
        x, y = self.project(np.array([self.places[n][0]]), np.array([self.places[n][1]]))
        return np.array([float(x[0]), float(y[0])])

    @functools.cached_property
    def coastline(self):
        """the coastline of Europe and the North Atlantic, in km in the projection: a list of rings (whole: cut, a continent would be closed by a straight line)"""
        R = []
        for p in coastlines.select(ZONE, ZONE_NEAR, crop=False):
            x, y = self.project(p[:, 1], p[:, 0])
            R.append(np.c_[x, y].astype(np.float32))
        return R

    @functools.cached_property
    def path(self):
        """the trip in km: (the long journey up to the last place but one, the last leg)"""
        Q = [self.place(n) for n in self.places]
        P1 = np.vstack([route.arc(Q[i], Q[i + 1], (-0.06, 0.05)[i % 2]) for i in range(len(Q) - 2)])
        P2 = route.arc(Q[-2], Q[-1], 0.12, 24)
        return P1, P2

    @functools.cached_property
    def terrain(self):
        """the terrain under each point of the path: ((terrains, distances) of the long journey, (terrains, distances) of the last leg)

        A terrain is "cart" (land), "longship" (sea) or "sled" (land north of 74° N), smoothed over 55 km so that it does not flicker along the coast.
        """
        P1, P2 = self.path
        P = np.vstack([P1, P2])
        e = 0.5  # pixels per km
        x0, y0 = P[:, 0].min() - 200, P[:, 1].min() - 200
        w, h = int((np.ptp(P[:, 0]) + 400) * e), int((np.ptp(P[:, 1]) + 400) * e)
        m = np.zeros((h, w), np.uint8)  # the land, around the trip
        for r in self.coastline:
            cv2.fillPoly(m, [np.int32((r - (x0, y0)) * e)], 255)

        def lat(p):
            return self.center[0] - p[1] / 111.2  # close enough near the central meridian

        def one(Q):
            D_ = route.lengths(Q)
            t = []
            for i, p in enumerate(Q):
                j = np.abs(D_ - D_[i]) < 55
                v = np.mean([m[int((q[1] - y0) * e), int((q[0] - x0) * e)] > 127 for q in Q[j]])
                t.append(("sled" if lat(p) > ICE_LATITUDE else "cart") if v > 0.5 else "longship")
            return t, D_

        return _merge_short_runs(*one(P1)), one(P2)

    @functools.cached_property
    def pace(self):
        """time -> fraction of the path travelled, as two arrays to interpolate: each mount stays on screen for at least 16 % of the journey (the short sledge run is slowed down)"""
        (t, D_), _ = self.terrain
        S = []  # (start, end) in km of each run on the same terrain
        i = 0
        while i < len(t):
            j = i
            while j + 1 < len(t) and t[j + 1] == t[i]:
                j += 1
            S.append((D_[i], D_[min(j + 1, len(t) - 1)]))
            i = j + 1
        L = D_[-1]
        w = np.array([max(b - a, 0.16 * L) for a, b in S])
        tt = np.r_[0, np.cumsum(w) / w.sum()]
        ff = np.r_[0, [b / L for a, b in S]]
        return tt, ff

    def appearances(self):
        """Return the moment (fraction of the shot) when the name of each place appears: when the track passes."""
        P1 = self.path[0]
        tt, ff = self.pace
        L1 = route.lengths(P1)

        def fraction_of_path(n):
            return float(L1[min(len(L1) - 1, int(np.argmin(np.hypot(*(P1 - self.place(n)).T))))] / L1[-1])

        def moment(f):
            return (0.05 + 0.60 * _inverse_smooth(float(np.interp(f, ff, tt)))) if f > 0 else 0.0

        names = list(self.places)
        app = {n: moment(fraction_of_path(n)) - 0.02 for n in names[1:-2]}
        app[names[0]] = 0.0
        app[names[-2]] = 0.64  # the camera moves in towards the arrival
        app[names[-1]] = 0.93
        return app


_TRIP = None  # the trip of the maps built without one: set by `configure`, else read on first use


def trip():
    """Return the trip of the film: the one set by `configure`, else `sea_chart.json` of the film folder, else the sample trip."""
    global _TRIP
    if _TRIP is None:
        for f in (os.path.join(engine.D, FILM_TRIP), SAMPLE_TRIP):
            if os.path.isfile(f):
                _TRIP = Trip.read(f)
                break
        else:
            raise ValueError(
                f"the sea chart has no trip: call sea_chart.configure(places={{name: (latitude, longitude), …}}) or write {FILM_TRIP} in the film folder"
            )
    return _TRIP


def configure(places=None, overlays=None, center=None, kraken=0, title=None):
    """Set the trip of the film (see the instructions at the top), and forget what was computed for the previous one.

    An argument left out keeps its setting; `kraken=None` removes the monster.
    """
    global _TRIP
    if places and len(places) < 3:
        raise ValueError("the map needs at least three places: the start, a stage, the arrival")
    try:
        old = trip()
    except ValueError:
        old = None
        if not places:
            raise
    _TRIP = Trip(
        places or old.places,
        overlays if overlays is not None else (old.overlays if old else ()),
        center or (old.center if old else None),
        (old.kraken if old else None) if kraken == 0 else kraken,
        title if title is not None else (old.title if old else ""),
    )


def project(lat, lon):
    """azimuthal equidistant projection centred on the centre of the trip of the film: (x, y) in km, north at the top"""
    return trip().project(lat, lon)


def coastline():
    """the coastline of Europe and the North Atlantic, in km in the projection of the trip of the film: a list of rings"""
    return trip().coastline


def path():
    """the trip of the film in km: (the long journey up to the last place but one, the last leg)"""
    return trip().path


def terrain():
    """the terrain under each point of the path of the trip of the film (see `Trip.terrain`)"""
    return trip().terrain


def pace():
    """time -> fraction of the path travelled, for the trip of the film (see `Trip.pace`)"""
    return trip().pace


def __getattr__(name):
    """Module attributes read from the trip of the film at the time they are asked for: PLACES, OVERLAYS, LAT0, LON0, KRAKEN."""
    if name in ("PLACES", "OVERLAYS", "LAT0", "LON0", "KRAKEN"):
        t = trip()
        return {"PLACES": t.places, "OVERLAYS": t.overlays, "LAT0": t.center[0], "LON0": t.center[1], "KRAKEN": t.kraken}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache(2)
def _parchment(W, H):
    """texture of the map: a worn skin, lighter or darker (a factor around 1)"""
    b = 1 + (_noise(W, H, 21, 160) - 0.5) * 0.30 + (_noise(W, H, 22, 30) - 0.5) * 0.14 + (_noise(W, H, 23, 5) - 0.5) * 0.07
    return b.astype(np.float32)


def _inverse_smooth(f):
    """the inverse of the engine's `smooth` (smooth step): x such that smooth(x) = f"""
    a, b = 0.0, 1.0
    for _ in range(30):
        m = (a + b) / 2
        if smooth(m) < f:
            a = m
        else:
            b = m
    return a


# ---------- names of places
@functools.lru_cache(40)
def _name_masks(txt, T):
    """a name in capitals T pixels high: (mask of the letters, mask of the halo, width of the text)"""
    f = engine.font("lum", T)
    e = T * 0.10  # space added between letters
    w = int(sum(f.getlength(c) + e for c in txt) + T * 1.6)
    h = int(T * 2.4)
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    x = T * 0.8
    for c in txt:
        dr.text((x, T * 0.55), c, 255, font=f)
        x += f.getlength(c) + e
    m = np.array(im)
    halo = map_labels.halo(m, max(3, int(T * 0.16)) | 1, T * 0.22)
    return m, np.clip(halo.astype(np.float32) * 1.9, 0, 255).astype(np.uint8), int(x - T * 0.8 - e)


def write_name(o, txt, p, k, left=False):
    """writes the name of a place next to the dot p with opacity k: white capitals, dark halo, a short line back to the dot; returns the image"""
    H, W = o.shape[:2]
    T = int(H * NAME_SIZE)
    m, halo, lg = _name_masks(txt, T)
    dx = int(H * 0.045)
    x = int(map_labels.beside(p[0], lg, "l" if left else "r", dx) - T * 0.8)  # the mask has a margin of 0.8 T on the left
    x = min(max(x, int(0.02 * W)), int(0.98 * W) - m.shape[1])
    y = int(p[1] - T * 1.25)
    paste(o, np.full((m.shape[0], m.shape[1], 3), NAME_HALO, np.uint8), cv2.convertScaleAbs(halo, alpha=0.88 * k), x, y)
    paste(o, np.full((m.shape[0], m.shape[1], 3), 255, np.uint8), cv2.convertScaleAbs(m, alpha=k), x, y)
    xa = p[0] + (-1 if left else 1) * H * 0.012
    xb = p[0] + (-1 if left else 1) * (dx - H * 0.008)
    cv2.line(o, (int(xa), int(p[1])), (int(xb), int(p[1])), tuple(int(c * k) for c in WHITE), max(1, int(H * 0.0022)), cv2.LINE_AA)
    return o


# ---------- figures: cart, longship, sledge
def _edge(m, h):
    """the pale edge that sets a figure of height h apart from the background: its mask, widened and softened"""
    return map_labels.halo(m, max(3, int(h * 0.05)) | 1, max(1.0, h * 0.012))


@functools.lru_cache(8)
def _silhouette(name, h):
    """the silhouette figures/NAME.png (black on white) at height h: (image, mask, pale edge); None if the file is missing"""
    read = silhouette(name, h)
    return None if read is None else (*read, _edge(read[1], h))


@functools.lru_cache(8)
def _wheel(name, h):
    """centre and radius of the cart wheel in its silhouette: (x, y, r), or None if it cannot be found"""
    f = _silhouette(name, int(h))
    if f is None:
        return None
    m = f[1]
    x0 = int(m.shape[1] * 0.62)  # the wheel is at the back, on the right
    c = cv2.HoughCircles(
        cv2.GaussianBlur(m[:, x0:], (0, 0), 1.2), cv2.HOUGH_GRADIENT, 1.5, h, param1=120, param2=24, minRadius=int(0.18 * h), maxRadius=int(0.34 * h)
    )
    if c is None:
        return None
    x, y, r = max(c[0], key=lambda q: q[1])  # the lowest circle
    return float(x) + x0, float(y), float(r)


def _move_ship(m, xx, yy, t):
    """the sail flaps, the hull rolls a little, the oars swing from the hull: a stroke, then back slightly raised"""
    h, w = m.shape
    mx, my = xx.copy(), yy.copy()
    mx -= 0.030 * h * np.sin(2 * math.pi * (t / 1.1) + yy / h * 5) * np.clip(1 - yy / (0.60 * h), 0, 1)
    my -= 0.022 * h * math.sin(2 * math.pi * t / 2.6 + 1.2)
    roll = 2.5 * math.sin(2 * math.pi * t / 2.6)
    zr = np.clip((yy - 0.80 * h) / (0.17 * h), 0, 1.25)  # the area of the oars, at the bottom
    cyc = 2 * math.pi * t / 1.3
    mx -= 0.16 * h * math.sin(cyc) * zr
    my += 0.035 * h * max(0.0, math.cos(cyc)) * zr
    return m, mx, my, roll


def _move_cart(m, name, xx, yy, t):
    """the man walks in front (legs like scissors), the horse follows (legs out of step from front to back), the wheel turns"""
    h, w = m.shape
    mx, my = xx.copy(), yy.copy()
    ro = _wheel(name, h)
    cyc = 2 * math.pi * t / 0.62
    z = np.clip((yy - 0.66 * h) / (0.30 * h), 0, 1)  # the legs, at the bottom
    xr = (ro[0] - ro[2] * 1.15) if ro else 0.62 * w
    man = xx < 0.20 * w
    horse = (xx >= 0.20 * w) & (xx < xr)
    cols = (m > 80).sum(0).astype(np.float32)
    xh = float((np.arange(w)[: int(0.20 * w)] * cols[: int(0.20 * w)]).sum() / max(1.0, cols[: int(0.20 * w)].sum()))  # the axis of the man
    mx -= np.where(man, 0.075 * h * math.sin(cyc) * np.sign(xx - xh) * z, 0) + np.where(horse, 0.060 * h * np.sin(cyc + xx / h * 7.5) * z, 0)
    my += np.where(man, 0.012 * h * abs(math.sin(cyc)), 0.016 * h * abs(math.sin(cyc + 0.8))) * (1 - z) * (xx < xr)
    if ro:  # the wheel is drawn again (rim, hub, spokes) in place of the old one
        cx_, cy_, r = ro
        r *= 1.10
        d = np.hypot(xx - cx_, yy - cy_)
        m = m.copy()
        m[(d < r * 1.02) & (yy > cy_ - 0.42 * r)] = 0
        an = t * 2.6
        cv2.circle(m, (int(cx_), int(cy_)), int(r * 0.93), 255, max(2, int(r * 0.13)), cv2.LINE_AA)
        cv2.circle(m, (int(cx_), int(cy_)), max(2, int(r * 0.20)), 255, -1, cv2.LINE_AA)
        for i in range(8):
            q = an + i * math.pi / 4
            cv2.line(m, (int(cx_), int(cy_)), (int(cx_ + r * 0.9 * math.cos(q)), int(cy_ + r * 0.9 * math.sin(q))), 255, max(1, int(r * 0.075)), cv2.LINE_AA)
    return m, mx, my, 0.0


def _move_sledge(m, xx, yy, t):
    """the reindeer, on the left, trot; the sledge glides in gentle jolts; the driver sways, his cloak flaps in the wind"""
    h, w = m.shape
    mx, my = xx.copy(), yy.copy()
    z = np.clip((yy - 0.60 * h) / (0.40 * h), 0, 1)  # the legs, at the bottom
    zone = np.clip((0.66 * w - xx) / (0.08 * w), 0, 1)  # the reindeer
    mx -= 0.055 * h * np.sin(2 * math.pi * t / 0.5 + xx / h * 8) * z * zone
    my += 0.022 * h * abs(math.sin(2 * math.pi * t / 0.5)) * (1 - z) * zone
    gl = 1 - zone  # the sledge
    mx -= 0.018 * h * math.sin(2 * math.pi * t / 1.1) * gl
    cond = np.clip((xx - 0.74 * w) / (0.05 * w), 0, 1) * np.clip((0.70 * h - yy) / (0.10 * h), 0, 1)  # the driver
    mx -= cond * (
        0.030 * h * math.sin(2 * math.pi * t / 1.5) * (1 - yy / (0.75 * h))
        + 0.020 * h * np.sin(2 * math.pi * t / 0.45 + yy / h * 9) * np.clip((xx - 0.82 * w) / (0.06 * w), 0, 1)
    )
    return m, mx, my, 0.0


def _animate(m, name, t):
    """brings the mask of a silhouette to life at time t, by warping it, 12 poses per second; returns the warped mask"""
    t = int(t * POSES_PER_SECOND) / float(POSES_PER_SECOND)
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if name == "black_longship":
        m, mx, my, ang = _move_ship(m, xx, yy, t)
    elif name == "cart":
        m, mx, my, ang = _move_cart(m, name, xx, yy, t)
    else:
        m, mx, my, ang = _move_sledge(m, xx, yy, t)
    o = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderValue=0)
    if ang:
        o = cv2.warpAffine(o, cv2.getRotationMatrix2D((w / 2, h * 0.85), ang, 1.0), (w, h), flags=cv2.INTER_LINEAR)
    return o


@functools.lru_cache(120)
def _loop_frame(name, h, i):
    """frame i of the loop rendered by Blender (figures/NAME/0001.png…): the mask for a figure of height h; None if it does not exist

    The render has a 22 % margin around the figure.
    """
    p = f"{FIGURES_DIR}/{name}/{i + 1:04d}.png"
    if not os.path.exists(p):
        return None
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., 3]
    k = h * 1.22 / a.shape[0]
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def _wind(o, m, pos, y, h, mirror, t):
    """the wind around the sledge: pale streaks rushing backwards"""
    sg = 1 if mirror else -1
    hh, ww = m.shape
    for i in range(7):
        r = np.random.default_rng(i * 13 + 5)
        ph = (t * r.uniform(0.7, 1.2) + r.uniform(0, 1)) % 1.0
        yl = y + hh * r.uniform(0.12, 0.92)
        L = ww * r.uniform(0.10, 0.22)
        xa = pos[0] - sg * (ww * (0.60 * ph - 0.15))
        al = math.sin(math.pi * ph) * 0.75
        c = tuple(int(v * al + 120 * (1 - al)) for v in FIGURE_EDGE)
        cv2.line(o, (int(xa), int(yl)), (int(xa - sg * L), int(yl + hh * 0.01 * math.sin(i))), c, max(1, int(h * 0.012)), cv2.LINE_AA)


def draw_figure(o, name, pos, h, angle=None, mirror=False, t=None):
    """puts the silhouette `name` (cart, black_longship, sled), h pixels high, centred on pos; t = time, to animate it

    Returns False if the figure is not in data/figures (nothing is drawn), True otherwise.
    """
    sq = _loop_frame(name, int(h), int(t * POSES_PER_SECOND) % LOOP_FRAMES) if t is not None else None
    if sq is not None:  # loop animated in Blender (skeleton)
        m = sq
        a = np.zeros(m.shape + (3,), np.uint8)
        rim = _edge(m, h)
    else:
        f = _silhouette(name, int(h))
        if f is None:
            return False
        a, m, rim = f
        if t is not None:
            m = _animate(m, name, t)
            rim = _edge(m, h)
    if mirror:
        a, m, rim = a[:, ::-1], m[:, ::-1], rim[:, ::-1]
    if angle is not None:
        hh, ww = m.shape
        S = int(math.hypot(hh, ww)) + 4
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), -math.degrees(angle), 1.0)
        M[0, 2] += (S - ww) / 2
        M[1, 2] += (S - hh) / 2
        a = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=WHITE)
        m = cv2.warpAffine(m, M, (S, S), flags=cv2.INTER_LINEAR)
        rim = cv2.warpAffine(rim, M, (S, S), flags=cv2.INTER_LINEAR)
    x, y = int(pos[0] - m.shape[1] / 2), int(pos[1] - m.shape[0] / 2)
    markers.drop_shadow(o, m, x + int(h * 0.10), y + int(h * 0.14), h * 0.05, 0.5, FIGURE_SHADOW)
    paste(o, np.full(a.shape, FIGURE_EDGE, np.uint8), rim, x, y)
    paste(o, np.full(a.shape, FIGURE_INK, np.uint8), m, x, y)
    if name == "sled" and t is not None:
        _wind(o, m, pos, y, h, mirror, t)
    return True


@functools.lru_cache(2)
def _kraken():
    """the engraving of the sea monster (figures/kraken.png), in grey levels; None if the file is missing"""
    p = f"{FIGURES_DIR}/kraken.png"
    if not os.path.exists(p):
        return None
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    g[int(h * 0.86) :, int(w * 0.88) :] = 0  # without the mark in the corner
    return g


# ---------- terrain under the trip
def _merge_short_runs(t, D_, shortest=SHORT_RUN):
    """runs shorter than `shortest` km (straits, islands) take the figure of their neighbour: no change of mount for a narrow sea"""
    t = list(t)
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(t):
            j = i
            while j + 1 < len(t) and t[j + 1] == t[i]:
                j += 1
            if t[i] != "sled" and D_[j] - D_[i] < shortest and not (i == 0 and j == len(t) - 1):
                v = t[i - 1] if i > 0 else t[j + 1]
                if v != t[i]:
                    t[i : j + 1] = [v] * (j - i + 1)
                    changed = True
            i = j + 1
    return t, D_


def draw_terrain_figure(o, P, tr, hd, H, n, time=0.0):
    """puts the figure of the current terrain at the tip of the track (hd, in pixels); it fades for a moment when the terrain changes

    tr: the track already drawn, in km; n: (terrains, distances) of the path, see `terrain`. Returns False if nothing was drawn.
    """
    (t, D_) = n
    L = route.lengths(tr)[-1]
    i = int(min(len(t) - 1, np.searchsorted(D_, L)))
    name = t[i]
    a = i
    while a > 0 and t[a - 1] == name:
        a -= 1
    b = i
    while b < len(t) - 1 and t[b + 1] == name:
        b += 1
    k = min(1.0, (L - D_[a]) / 90 + (1.0 if a == 0 else 0.0), (D_[b] - L) / 90 + (1.0 if b == len(t) - 1 else 0.0))  # 90 km to appear or to fade
    k = max(0.0, k)
    if k < 0.05:
        return False
    v = tr[-1] - tr[max(0, len(tr) - 4)]
    hh = H * FIGURE_HEIGHT[name] * (0.6 + 0.4 * k)
    return draw_figure(o, name if name != "longship" else "black_longship", hd - np.array([0, hh * 0.40]), hh, None, mirror=v[0] > 0, t=time)


# ---------- the map
def _sea_background(W, H, T, rings):
    """the map without the trip: sea and land on a worn skin, ripples, shoreline, shadow on the land side: (image in real numbers, share of land from 0 to 1)"""
    m = coastlines.land_mask((T(r) for r in rings), W, H, around=1, limit=3)
    pe = _parchment(W, H)[..., None]
    sea = np.array(SEA, np.float32) * pe
    land = np.array(LAND, np.float32) * (pe * 0.5 + 0.5)
    k = (m.astype(np.float32) / 255)[..., None]
    o = sea * (1 - k) + land * k
    dist = coastlines.coast_distance(m)
    ripples = sum(coastlines.band(dist, r0, 1.6) * a for r0, a in ((7, 0.34), (15, 0.22), (25, 0.13)))
    o += cv2.resize(ripples.astype(np.float32), (W, H))[..., None] * np.array(RIPPLE, np.float32)
    o = coastlines.shoreline(o, m, SHORELINE, max(0.8, H / 1300), 1.6)
    din = cv2.resize(coastlines.coast_distance(m, inland=True), (W, H))
    o *= (1 - 0.30 * np.exp(-din / 9.0) * k[..., 0])[..., None]
    return o, k


def _graticule(o, k, W, H, T, project):
    """meridians (every 10°) and parallels (every 5°), pale, on the sea only"""
    g = np.zeros((H, W), np.uint8)
    for la in PARALLELS:
        lo_ = np.linspace(-40, 80, 90)
        x_, y_ = project(np.full(90, float(la)), lo_)
        route.stroke(g, T(np.c_[x_, y_]), (255, 1), low=-4 * W, high=5 * W)
    for lo_ in MERIDIANS:
        la_ = np.linspace(38, 86, 60)
        x_, y_ = project(la_, np.full(60, float(lo_)))
        route.stroke(g, T(np.c_[x_, y_]), (255, 1), low=-4 * W, high=5 * W)
    o += (g.astype(np.float32) / 255 * 0.16)[..., None] * (1 - k) * np.array(GRID, np.float32)


def _engrave_kraken(o, k, W, H, T, scale, t, trip):
    """the monster, a pale engraving fixed to the map, on the sea only; its tentacles wave"""
    kr = _kraken() if trip.kraken else None
    if kr is None:
        return
    tk = t * 0.5
    hk, wk = kr.shape
    yk, xk = np.mgrid[0:hk, 0:wk].astype(np.float32)
    A = 0.004 * wk * np.clip(np.hypot(xk - wk * 0.45, yk - hk * 0.5) / (0.22 * wk), 0, 1)  # the centre moves less than the tentacles
    kr = cv2.remap(
        kr,
        xk + A * np.sin(2 * math.pi * (tk / 3.2 + yk / (0.22 * wk))),
        yk + A * np.cos(2 * math.pi * (tk / 3.9 + xk / (0.22 * wk))),
        cv2.INTER_LINEAR,
        borderValue=0,
    )
    kx, ky = trip.project(np.array([trip.kraken[0]]), np.array([trip.kraken[1]]))
    pc = T(np.array([float(kx[0]), float(ky[0])]))
    kw = trip.kraken[2] * scale
    kh = kw * kr.shape[0] / kr.shape[1]
    x0, y0 = int(pc[0] - kw / 2), int(pc[1] - kh / 2)
    if kw > 8 and x0 < W and y0 < H and x0 + kw > 0 and y0 + kh > 0:
        g = cv2.resize(kr, (int(kw), int(kh)), interpolation=cv2.INTER_AREA if kw < kr.shape[1] else cv2.INTER_CUBIC)
        a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x0 + g.shape[1]), min(H, y0 + g.shape[0])
        gg = g[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0].astype(np.float32) / 255 * (1 - k[b0:b1, a0:a1, 0]) * 0.80
        o[b0:b1, a0:a1] += gg[..., None] * (np.array(ENGRAVING, np.float32) - o[b0:b1, a0:a1])


def _compass_rose(o, W, H, look):
    """the compass rose, at the top right: (x of the centre, y of the centre, radius), in pixels"""
    cx, cy, r = int(0.93 * W), int(0.25 * H), int(0.055 * H)
    for i in range(8):
        an = i * math.pi / 4
        rr = r * (1 if i % 2 == 0 else 0.55)
        point = [
            (cx + rr * math.sin(an), cy - rr * math.cos(an)),
            (cx + r * 0.13 * math.sin(an + 1.57), cy - r * 0.13 * math.cos(an + 1.57)),
            (cx, cy),
            (cx + r * 0.13 * math.sin(an - 1.57), cy - r * 0.13 * math.cos(an - 1.57)),
        ]
        cv2.fillPoly(o, [np.int32(point)], look.pale if i % 2 == 0 else look.ice, cv2.LINE_AA)
    return cx, cy, r


class SeaMap:
    """the map of a trip; the title shows at the top left during the first half of the shot

    `title`: None for the title of the trip, "" for none; `trip`: a `Trip`, by default the trip of the film (see
    `configure`); `look`: a `Look`, by default `engraved_look()`.
    """

    def __init__(self, title=None, trip=None, look=None):
        self.title, self.trip, self.look = title, trip, look or engraved_look()

    def image(self, t, d, W, H, under=None):
        """the image of the map t seconds after the start of a shot of d seconds, W x H pixels"""
        journey, look = self.trip or trip(), self.look
        title = journey.title if self.title is None else self.title
        u = min(1.0, t / max(d, 0.1))
        re = d - t  # seconds left
        P1, P2 = journey.path
        tt, ff = journey.pace
        # how far the two tracks have gone, and the framing
        q1 = float(np.interp(smooth((u - 0.05) / 0.60), tt, ff))  # fraction of the long journey drawn
        q2 = smooth((u - 0.82) / 0.14)  # fraction of the last leg
        zo = smooth((u - 0.64) / 0.20)  # moving in towards the arrival
        tr1, h1 = route.cut(P1, max(q1, 1e-3))
        tr2, h2 = route.cut(P2, max(q2, 1e-3))
        band = W / engine.BANDS if engine.BANDS else H  # height visible between the black bars of a wide format; the whole frame without bars
        dep = 1 - smooth(u / 0.14)
        arrival = smooth((u - 0.88) / 0.12)
        scale = band / (
            (WIDE_VIEW * (1 - zo) + ARRIVAL_VIEW * zo) * (1 - 0.62 * dep) * (1 - 0.42 * arrival)
        )  # pixels per km: close at the start, back, then a final push in
        c = h1 * (1 - zo) + ((P2[0] + P2[-1]) / 2) * zo  # the camera follows the tip of the track, then frames the last leg
        c = c * (1 - arrival) + P2[-1] * arrival
        c = c + np.array([0.0, -60.0]) * (1 - zo) * (1 - q1) * (1 - dep)
        T = View(c, scale, W, H)

        o, k = _sea_background(W, H, T, journey.coastline)
        _graticule(o, k, W, H, T, journey.project)
        _engrave_kraken(o, k, W, H, T, scale, t, journey)
        o = np.clip(o, 0, 255).astype(np.uint8)

        # the trip: a solid red line with a dark edge
        ep = max(2, int(H * TRACK_WIDTH))
        for q, tr in ((q1, tr1), (q2, tr2)):
            p = T(tr)
            if q > 0.002 and len(p) > 1:
                route.stroke(o, p, (DARK_RED, ep * 2 + 2), (RED, ep + 1), low=-4 * W, high=5 * W)

        # the figure at the tip of the track; failing that (start, arrival, missing figure), a pulsing dot
        hd = T(h2 if q2 > 0.002 else h1)
        fig = False
        n1, n2 = journey.terrain
        if 0.002 < q2 < 0.998:
            fig = draw_terrain_figure(o, P2, tr2, hd, H, n2, t)
        elif 0.002 < q1 < 0.998 and q2 <= 0.002:
            fig = draw_terrain_figure(o, P1, tr1, hd, H, n1, t)
        if not fig:
            cv2.circle(o, tuple(np.int32(hd)), int(H * 0.011), RED, -1, cv2.LINE_AA)
            cv2.circle(o, tuple(np.int32(hd)), int(H * (0.018 + 0.006 * math.sin(t * 5))), RED, max(1, ep // 2), cv2.LINE_AA)
        o = look.grade(o, 0.55)

        # photos of the trip shown over the map, when the track reaches their place
        app = journey.appearances()
        for n, ph in journey.overlays:
            if n not in app:
                raise ValueError(f"overlay: '{n}' is not a place of the map ({', '.join(journey.places)})")
            a = min(1.0, max(0.0, (u - app[n] + 0.03) / 0.05)) * min(1.0, max(0.0, (app[n] + 0.12 - u) / 0.05))
            if a > 0 and ph in FILES:
                o = cv2.addWeighted(o, 1 - 0.24 * a, look.grade(view(photo(ph, int(W * 1.3)), W, H, 0.5, 0.5, 1.04 + 0.04 * u), 0.8), 0.24 * a, 0)

        # the places already reached: a dot, and their name (the last one is written on the left of its dot)
        for n in journey.places:
            p = T(journey.place(n))
            a = t - app[n] * d
            if a <= 0 or not (0 < p[0] < W and 0.14 * H < p[1] < 0.86 * H):
                continue
            cv2.circle(o, tuple(np.int32(p)), int(H * PLACE_RADIUS), look.pale, -1, cv2.LINE_AA)
            cv2.circle(o, tuple(np.int32(p)), int(H * PLACE_RADIUS), PLACE_OUTLINE, max(1, ep // 3), cv2.LINE_AA)
            opacity = min(1.0, a / 0.5) * min(1.0, max(0.0, (re - 0.2) / 0.3))
            if opacity > 0:
                o = write_name(o, n.upper(), p, opacity, left=(n == list(journey.places)[-1]))

        if title and u < 0.45:
            o = look.write(o, title, 0.045, 0.215, TITLE_SIZE, "ital", t - 0.4, min(re, d * 0.45 - t) - 0.1, spacing=0.04, step=0.02, shadow=0.4)
        cx, cy, r = _compass_rose(o, W, H, look)
        o = look.write(o, "N", cx / W - 0.006, cy / H - r / H - 0.012, 0.030, "lum", t - 0.3, re - 0.2, spacing=0, step=0.02, shadow=0.3)
        return o
