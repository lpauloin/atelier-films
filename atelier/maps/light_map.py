"""Light travel map for any country: real coastline, a track drawn from stage to stage, a camera that follows it.

`LightMap` is a view: put it in a shot of the montage, like a photo.

    from atelier import project
    from atelier.core.montage import Chapter, P
    from atelier.maps.light_map import LightMap

    STAGES = [
        ("Lyon", (45.76, 4.84)),                   # name, (latitude, longitude)
        ("Marseille", (43.30, 5.37), "IMG_1677"),  # 3rd value: what rides at the tip of the track up to this stage
        ("Nice", (43.70, 7.27)),
        ("Ajaccio", (41.93, 8.74), None, True),    # 4th value: True = by plane or by boat, drawn as a dashed line
    ]

    def film():
        return [Chapter("the trip", "MUSIC", 0, [P(LightMap(STAGES, "Heading south", paper=True), 16)])]

What happens during the shot: the whole trip and the title first, then the camera moves in and follows the track
leg after leg (from one tenth to six sevenths of the shot); each name appears when the track arrives; the camera
moves back at the end.

What rides at the tip of the track (3rd value of a stage) is either:
- the name of a cut-out photo of the film (its mask is in work/masques, see `atelier matte`): it becomes a
  sticker with a white edge that wobbles;
- the name of a drawing `visuels/carte/NAME.png` (with transparency): it points in the direction of travel (a
  plane, a boat).

Options of `LightMap(stages, title="", …)`:
- `title`: written in capitals at the top left while the whole trip is shown;
- `paper=True`: a map on paper (cream sea, grain, serif names written on the map itself); otherwise bright flat
  colours and names in white boxes;
- `labels=[("FRANCE", (lat, lon)), ("MEDITERRANEAN", (lat, lon), "sea")]`: names of countries and seas;
- `relief=[([(lat, lon), …], height from 0 to 1, width in degrees), …]`: drawn mountain ranges (a ridge line, or a
  single point for a massif);
- `rivers=[[(lat, lon), …], …]`: blue lines under the track;
- `decor=[(name, (lat, lon), size, rank), …]`: small drawings `visuels/carte/name.png` put on the map; `size` is a
  fraction of the image height; each one pops up when the track gets near stage `rank`;
- `margin=0.22`: fraction of the image left free around the trip when the whole trip is shown;
- `max_zoom=3.6`: how close the camera may get on a short leg;
- `size=0.15`: height of the sticker, as a fraction of the image height.
The former French names still work: `titre`, `papier`, `mentions` (with "mer"), `fleuves`, `marge`, `zmax`,
`taille`, and the class name `CarteClaire`.

Data: the Natural Earth "10m land" coastline (public domain), file `data/cotes/ne_10m_land.shp`
(https://www.naturalearthdata.com/downloads/10m-physical-vectors/). It is read when the first image is drawn, once
per process. The `data/` folder can be moved with the `ATELIER_DATA` environment variable.

For a fixed map where a dot draws the trip day after day: `itinerary.RouteMap`. For an old sea chart, in the saga
style: `sea_chart.SeaMap`.
"""

import functools
import math
import os

import cv2
import numpy as np

from atelier import paths, project
from atelier.core import engine
from atelier.core.engine import ecrire, lisse, sort
from atelier.core.photos import coller
from atelier.maps import coastlines, map_labels, markers, route_line as route, shading
from atelier.maps.projection import Equirectangular, View

COASTLINE_FILE = paths.DATA + "/cotes/ne_10m_land.shp"

# ---------- colours (blue, green, red)
SEA, LAND, SHORE = (214, 186, 120), (176, 222, 226), (120, 150, 150)  # map in flat colours
SEA_PAPER, LAND_PAPER, SHORE_PAPER = (212, 198, 160), (208, 230, 240), (84, 104, 124)  # map on paper
TRACK = (45, 40, 205)  # the trip and the stage dots
WHITE = (255, 255, 255)
PAPER_INK, PAPER_HALO = (22, 28, 52), (224, 240, 246)  # names written on the paper itself
BOX_INK = (60, 40, 30)  # names in their white box, and the title
COUNTRY_INK_PAPER, SEA_INK_PAPER = (34, 48, 72), (104, 70, 36)
RIVER, RIVER_HIGHLIGHT = (206, 178, 120), (224, 204, 160)
# tints of the drawn relief: (altitude from 0 to 1.35, colour), from the plain to the pale summits
RELIEF_TINTS = [(0.0, (184, 226, 208)), (0.30, (176, 222, 222)), (0.65, (156, 204, 226)), (1.0, (160, 196, 218)), (1.35, (244, 246, 246))]
RELIEF_TINTS_PAPER = [
    (0.0, (168, 208, 186)),
    (0.14, (176, 214, 200)),
    (0.34, (196, 222, 232)),
    (0.65, (160, 192, 214)),
    (1.0, (132, 166, 194)),
    (1.35, (236, 244, 248)),
]

# ---------- sizes, as fractions of the image height
TITLE_SIZE, LABEL_SIZE = 0.060, 0.050
NAME_SIZE, NAME_SIZE_PAPER = 0.040, 0.056
TRACK_WIDTH = 0.006
DOT_RADIUS, DOT_HALO_RADIUS = 0.009, 0.015
DASH_STEP = 0.022
LEG_SAG = 0.10  # how much a leg is bent, as a fraction of its length

# ---------- timeline, as fractions of the shot
START, TRAVEL = 0.10, 0.76  # the track starts at START and takes TRAVEL to be fully drawn
ARRIVAL = 0.86  # the figure and the names fade, the camera moves back
ZONE_MARGIN = coastlines.ZONE_MARGIN  # degrees kept around the requested zone when a continent is cut


def french_keywords(**names):
    """decorator: the function also accepts these former French keyword names (`french_name="english_name"`)"""

    def wrap(function):
        @functools.wraps(function)
        def call(*args, **keywords):
            for french, english in names.items():
                if french in keywords:
                    if english in keywords:
                        raise TypeError(f"{function.__qualname__}: give {english} or {french}, not both")
                    keywords[english] = keywords.pop(french)
            return function(*args, **keywords)

        return call

    return wrap


# the coastline reader, the drawings and the stickers are shared with the other maps; their names here are kept for the montages and the styles
coastline_file = coastlines.coastline_file
coastline_polygons = coastlines.land_polygons
_rings = _anneaux = coastlines.rings
_sticker = markers.sticker
_drawing = _dessin = markers.drawing


@functools.lru_cache(4)
def _paper_grain(W, H):
    """grain of the paper and slightly darker edges: the factor the map is multiplied by"""
    r = np.random.default_rng(3)
    g = sum(
        cv2.resize(r.random((H // k + 2, W // k + 2), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * a
        for k, a in ((1, 0.035), (max(2, H // 240), 0.04), (H // 12, 0.05))
    )
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    v = ((x / W - 0.5) ** 2 + (y / H - 0.5) ** 2) * 0.22
    return (1.03 - g - v).astype(np.float32)


def _name_on_paper(o, txt, x, y, a):
    """stage name written on the map itself, in serif letters, with a pale halo so that it stays readable over the relief"""
    H, W = o.shape[:2]
    T = NAME_SIZE_PAPER
    l = engine.largeur(txt, "bask", T) * H
    xc = min(max(x, l / 2 + 0.02 * W), W - l / 2 - 0.02 * W)
    yb = y + 0.078 * H
    r = int(T * H * 0.5)
    if yb + r > H or a <= 0:
        return o
    x0, x1, y0, y1 = int(max(0, xc - l / 2 - 2 * r)), int(min(W, xc + l / 2 + 2 * r)), int(max(0, yb - T * H - 2 * r)), int(min(H, yb + 2 * r))
    m = ecrire(np.zeros((H, W, 3), np.uint8), txt, xc / W, yb / H, T, "bask")[y0:y1, x0:x1, 0]
    halo = (np.clip(map_labels.halo(m, r // 2 * 2 + 1, r * 0.45, ellipse=True).astype(np.float32) / 255 * 1.5, 0, 1) * 0.88 * a)[..., None]
    letters = (m.astype(np.float32) / 255 * a)[..., None]
    z = o[y0:y1, x0:x1].astype(np.float32)
    z = z * (1 - halo) + np.array(PAPER_HALO, np.float32) * halo
    o[y0:y1, x0:x1] = (z * (1 - letters) + np.array(PAPER_INK, np.float32) * letters).astype(np.uint8)
    return o


def _name_in_box(o, txt, x, y, a):
    """stage name in a rounded white box, dark text"""
    H, W = o.shape[:2]
    T = NAME_SIZE
    l = engine.largeur(txt, "rond", T) * H
    h = int(T * H * 1.5)
    w = int(l + T * H * 1.1)
    x0 = int(min(max(x - w / 2, 0.01 * W), W - w - 0.01 * W))
    y0 = int(y + 0.026 * H)
    r = h // 2
    if y0 + h > H or a <= 0:
        return o
    c = o.copy()
    cv2.rectangle(c, (x0 + r, y0), (x0 + w - r, y0 + h), WHITE, -1)
    cv2.circle(c, (x0 + r, y0 + r), r, WHITE, -1, cv2.LINE_AA)
    cv2.circle(c, (x0 + w - r, y0 + r), r, WHITE, -1, cv2.LINE_AA)
    o[:] = cv2.addWeighted(o, 1 - a, c, a, 0)
    return ecrire(o, txt, (x0 + w / 2) / W, (y0 + h * 0.70) / H, T, "rond", coul=BOX_INK, alpha=a)


def _stage_name(o, txt, x, y, a, paper=False):
    """writes the name of a stage under its dot (x, y in pixels) with opacity a; returns the image"""
    return _name_on_paper(o, txt, x, y, a) if paper else _name_in_box(o, txt, x, y, a)


class LightMap:
    """the map of a trip: the whole trip first, then the camera frames each leg in turn and moves back at the end"""

    @french_keywords(etapes="stages", titre="title", marge="margin", taille="size", mentions="labels", zmax="max_zoom", papier="paper", fleuves="rivers")
    def __init__(self, stages, title="", margin=0.22, size=0.15, labels=(), relief=(), decor=(), max_zoom=3.6, paper=False, rivers=()):
        if len(stages) < 2:
            raise ValueError("a travel map needs at least two stages: [(name, (latitude, longitude)), …]")
        self.stages = [tuple(x) + (None, False)[len(x) - 2 :] for x in stages]  # (name, (lat, lon), figure, dashed)
        self.title, self.margin, self.size, self.max_zoom = title, margin, size, max_zoom
        self.labels, self.relief, self.decor, self.rivers = labels, relief, decor, rivers
        self.paper = paper
        self.sea, self.land, self.shore = (SEA_PAPER, LAND_PAPER, SHORE_PAPER) if paper else (SEA, LAND, SHORE)
        self._relief_images = {}  # {(W, H): image of the relief}

    def _projection(self, W, H):
        """the projection that fits the whole trip in the image: (function (lats, lons) -> pixels, zone (lat0, lat1, lon0, lon1) to draw)

        Longitudes are squeezed by the cosine of the mean latitude: shapes are right in the middle of the map.
        """
        la = np.array([e[1][0] for e in self.stages])
        lo = np.array([e[1][1] for e in self.stages])
        T0 = Equirectangular.fit(la, lo, W, H, self.margin)
        k, c = T0.scale, T0.squeeze
        return T0, (la.min() - H / k, la.max() + H / k, lo.min() - W / k / c, lo.max() + W / k / c)

    def _relief_image(self, W, H, T0):
        """the drawn relief (see the `relief` option): image of the land, twice the size of the screen, pale so that names stay readable"""
        if (W, H) in self._relief_images:
            return self._relief_images[W, H]
        S = 2
        w, h = W * S, H * S
        deg = abs(T0([1.0], [0.0])[0][1] - T0([0.0], [0.0])[0][1]) * S  # pixels per degree
        ridges = [(np.int32(T0([a for a, b in pts], [b for a, b in pts]) * S), ht, lg * deg) for pts, ht, lg in self.relief]
        z = shading.uneven(shading.ridge_heights((h, w), ridges), deg)  # altitude, with uneven ridges
        light = shading.hillshade(z, deg)
        N = RELIEF_TINTS_PAPER if self.paper else RELIEF_TINTS
        o = shading.tint(z, [n[0] for n in N], [n[1] for n in N])
        self._relief_images[W, H] = np.clip(o * light[..., None], 0, 255).astype(np.uint8)
        return self._relief_images[W, H]

    def _background(self, W, H, V, T0, zone, c=None, z=1.0):
        """the map without the trip: sea, land (or relief), pale lines in the sea along the coast, shoreline, paper grain

        V: the camera function (map pixels -> screen pixels); c, z: its centre and zoom, to frame the relief.
        """
        m = coastlines.land_mask((V(T0(r[:, 1], r[:, 0])) for r in _rings(*[round(x, 1) for x in zone])), W, H)
        k = (m.astype(np.float32) / 255)[..., None]
        if self.relief and c is not None:
            framing = View(c, z, W, H).matrix(2)  # the relief is drawn twice the size of the screen
            te = cv2.warpAffine(self._relief_image(W, H, T0), framing, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        else:
            te = np.array(self.land, np.float32)
        o = np.array(self.sea, np.float32) * (1 - k) + te * k
        d = cv2.resize(coastlines.coast_distance(m), (W, H))
        for r0, f in ((10, 0.5), (24, 0.28), (42, 0.14)):
            o += (coastlines.band(d, r0, 2.6) * f)[..., None] * (255 - o) * (1 - k)  # pale lines in the sea
        o = coastlines.shoreline(o, m, self.shore, max(1.0, H / 900), 1.5)
        if self.paper:
            o *= _paper_grain(W, H)[..., None]  # grain and slightly darker edges, like a sheet of paper
        return np.clip(o, 0, 255).astype(np.uint8)

    def _camera(self, P, q, u, W, H):
        """where the camera looks when the track has reached q (counted in legs): (centre in map pixels, zoom)

        A sliding average of the legs, so that it never jumps; the whole trip at the start and at the end of the shot.
        """
        n = len(P) - 1
        Z = [float(np.clip(W * 0.26 / max(1.0, np.hypot(*(P[i + 1] - P[i]))), 1.0, self.max_zoom)) for i in range(n)]  # a short leg is seen from close
        Mi = [(P[i] + P[i + 1]) / 2 for i in range(n)]
        pw = np.array([math.exp(-(((q - i - 0.5) / 0.75) ** 2) / 2) for i in range(n)])
        pw /= pw.sum()
        z = math.exp(sum(math.log(Z[i]) * pw[i] for i in range(n)))
        c = sum(Mi[i] * pw[i] for i in range(n))
        g = lisse(u / 0.14) * (1 - lisse((u - 0.84) / 0.16))
        z = math.exp(math.log(z) * g)
        c = c * g + np.array([W / 2, H / 2]) * (1 - g)
        return c, z

    def _draw_decor(self, o, V, T0, q, u, z, H):
        """the small drawings put on the map: each one pops up when the track gets near its stage"""
        for name, (la, lo), ta, i in self.decor:
            k = sort((q - i + 0.9) / 0.25, 3) if u > START else 0.0
            if k > 0:
                b, gm = _drawing(name, max(8, int(H * ta * z**0.45 * (0.4 + 0.6 * k))))
                p = V(T0([la], [lo]))[0]
                coller(o, b, gm, int(p[0] - b.shape[1] / 2), int(p[1] - b.shape[0] / 2))

    def _write_labels(self, o, V, T0, W, H):
        """the names of countries and seas, as long as they are in the frame; returns the image"""
        for txt, (la, lo), *where in self.labels:
            p = V(T0([la], [lo]))[0]
            if not (0.08 * W < p[0] < 0.92 * W and 0.1 * H < p[1] < 0.9 * H):
                continue
            at_sea = bool(where) and where[0] in ("sea", "mer")
            if self.paper:
                font, colour, alpha = "lum", (SEA_INK_PAPER if at_sea else COUNTRY_INK_PAPER), 1.0
            else:  # tone on tone: the colour of the background, darkened
                font, colour, alpha = "rond", tuple(int(x * 0.52) for x in (self.sea if at_sea else self.land)), 0.9
            o = ecrire(o, txt, p[0] / W, p[1] / H, LABEL_SIZE, font, coul=colour, inter=0.25, alpha=alpha)
        return o

    def _draw_rivers(self, o, V, T0, W, H):
        """the rivers: a smooth blue line, under the track"""
        for pts in self.rivers:
            line = V(T0([a for a, b in pts], [b for a, b in pts]))
            route.stroke(o, line, (RIVER, max(3, int(H * 0.008))), (RIVER_HIGHLIGHT, max(1, int(H * 0.003))), low=-3 * W, high=4 * W)

    def _draw_track(self, o, V, P, q, u, W, H):
        """the track, from the finished legs to the current one: returns (tip of the track, direction of travel, figure to put there or None)

        Each leg is slightly curved, to one side then the other; a leg by plane is dashed.
        """
        ep = max(3, int(H * TRACK_WIDTH))
        tip, direction, fig = V(P[0]), None, None
        for i in range(len(P) - 1):
            f = min(1.0, max(0.0, q - i)) if u > START else 0.0  # fraction of the leg already drawn
            if f <= 0:
                break
            C = V(route.arc(P[i], P[i + 1], route.alternate(i, LEG_SAG), max(2, int(240 * f)), upto=f))
            if self.stages[i + 1][3]:
                for k in route.dashed_segments(C, H * DASH_STEP):
                    cv2.line(o, tuple(np.int32(np.clip(C[k], -W, 2 * W))), tuple(np.int32(np.clip(C[k + 1], -W, 2 * W))), TRACK, ep, cv2.LINE_AA)
            else:
                route.stroke(o, C, (WHITE, ep * 2 + 2), (TRACK, ep), low=-3 * W, high=4 * W)
            tip = C[-1]
            direction = C[-1] - C[max(0, len(C) - 12)]
            fig = self.stages[i + 1][2] if f < 1 else None
        return tip, direction, fig

    def _draw_stage_dots(self, o, PV, q, t, W, H):
        """the stage dots: each one swells when the track arrives (the first one, right from the start)"""
        for i in range(len(self.stages)):
            a = (q - i + 0.12) if i else t * 2
            if a > 0 and -50 < PV[i][0] < W + 50 and -50 < PV[i][1] < H + 50:
                k = sort(a / 0.3, 3)
                markers.dot(o, PV[i], int(H * DOT_RADIUS * k), TRACK, int(H * DOT_HALO_RADIUS * k))

    def _write_stage_names(self, o, PV, q, u, t, d, W, H):
        """the names of the stages near the track: they appear on arrival and fade before the camera moves back; returns the image"""
        n = len(self.stages) - 1
        for i, e in enumerate(self.stages):
            a = (q - i + 0.08) / n * d if i else t - 0.3  # seconds since the track arrived
            if i < n and q > i + 0.92 and np.hypot(*(PV[i] - PV[i + 1])) < 0.16 * H:
                continue  # two stages close to each other: the name of the previous one goes away, so that they do not overlap
            if a > 0 and e[0] and abs(i - q) < 1.6 and 0.04 * W < PV[i][0] < 0.96 * W and 0.08 * H < PV[i][1] < 0.90 * H:
                opacity = min(1.0, a / 0.4) * (1 - lisse((u - ARRIVAL) / 0.05)) * min(1.0, max(0.0, 1.6 - abs(i - q)) / 0.3)
                o = _stage_name(o, e[0], PV[i][0], PV[i][1], opacity, self.paper)
        return o

    def _draw_figure(self, o, fig, tip, direction, t, H):
        """what rides at the tip of the track: a drawing turned in the direction of travel, or a cut-out photo that wobbles; with its shadow"""
        is_drawing = os.path.exists(project.D + "/visuels/carte/" + fig + ".png")
        if is_drawing:
            b, gm = _drawing(fig, int(H * self.size * 0.8))
            pd = max(b.shape[:2]) // 3  # margin to turn without cropping
            b = cv2.copyMakeBorder(b, pd, pd, pd, pd, cv2.BORDER_CONSTANT, value=WHITE)
            gm = cv2.copyMakeBorder(gm, pd, pd, pd, pd, cv2.BORDER_CONSTANT, value=0)
            ang = float(np.clip(-math.degrees(math.atan2(*(direction[::-1]))), -80, 80))
        else:
            b, gm = _sticker(fig, int(H * self.size))
            ang = (3.5, -2.5, 1.5, -3.0)[int(t * 8) % 4]
        bb, gg = markers.turned(b, gm, ang)
        x, y = int(tip[0] - b.shape[1] / 2), int(tip[1] - b.shape[0] * (0.5 if is_drawing else 0.98))  # a drawing is centred on the tip, a photo stands on it
        markers.drop_shadow(o, gg, x + int(H * 0.006), y + int(H * 0.010), H * 0.006, 0.4)
        coller(o, bb, gg, x, y)

    def image(self, t, d, W, H, dessous=None):
        """the image of the map t seconds after the start of a shot of d seconds, W x H pixels"""
        u = min(1.0, t / max(d, 0.1))
        T0, zone = self._projection(W, H)
        P = T0([e[1][0] for e in self.stages], [e[1][1] for e in self.stages])  # the stages, in map pixels
        n = len(P) - 1
        q = min(n - 1e-6, lisse((u - START) / TRAVEL) * n)  # how far the track has gone, counted in legs
        c, z = self._camera(P, q, u, W, H)

        V = View(c, z, W, H)
        o = self._background(W, H, V, T0, zone, c, z)
        self._draw_decor(o, V, T0, q, u, z, H)
        o = self._write_labels(o, V, T0, W, H)
        self._draw_rivers(o, V, T0, W, H)
        tip, direction, fig = self._draw_track(o, V, P, q, u, W, H)
        PV = V(P)
        self._draw_stage_dots(o, PV, q, t, W, H)
        o = self._write_stage_names(o, PV, q, u, t, d, W, H)
        if fig and START < u < ARRIVAL:
            self._draw_figure(o, fig, tip, direction, t, H)
        if self.title:
            title = self.title.upper()
            visible = min(d - t, d * 0.16 - t) - 0.2  # the title goes away before the camera moves in
            o = ecrire(
                o, title, 0.045, 0.11, TITLE_SIZE, "lum" if self.paper else "rond", coul=BOX_INK, t=t - 0.3, sortie=visible, inter=0.10, centre=False, pas=0.03
            )
        return o


CarteClaire = LightMap  # former name
