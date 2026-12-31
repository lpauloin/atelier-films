"""Fixed travel map, easy to follow: a dot moves and draws the trip as a dotted line, day after day, with no camera move at all.

`RouteMap` is a view, to put in a shot of the montage. It is shown several times in a film: once per day (or per
part of the trip), then one last time with the whole route. The map does not move from one appearance to the next:
the stages already travelled stay faded, those of the day are bright, and the title of the day is always at the
same place.

    from atelier import project
    from atelier.core.montage import Chapter, P
    from atelier.maps.itinerary import RouteMap

    STAGES = [("Lyon", (45.76, 4.84)), ("Marseille", (43.30, 5.37)), ("Nice", (43.70, 7.27)), ("Ajaccio", (41.93, 8.74))]
    DAYS = [  # title, subtitle, date, rank of the first stage, rank of the last stage
        ("MARSEILLE", "the harbour", "May 3", 0, 1),
        ("NICE", "the bay", "May 4", 1, 2),
        ("AJACCIO", "the island", "May 5", 2, 3),
    ]

    def film():
        shots = [
            P(RouteMap(STAGES, DAYS, 0), 10),      # the first day: from Lyon to Marseille
            P(RouteMap(STAGES, DAYS, "all"), 14),  # the last map: the whole trip drawn in one go, without a title
        ]
        return [Chapter("the trip", "MUSIC", 0, shots)]

Stages are written as for `light_map.LightMap`: (name, (latitude, longitude)); a 3rd and a 4th value are accepted
and ignored, so that one list can feed both maps. A day may cover several stages (from 1 to 3 for instance);
subtitle and date may be empty.

Options of `RouteMap(stages, days, day, …)`:
- `day`: the rank of the day in `days`, or "all";
- `when=(0.12, 0.62)`: (start, length) of the drawing, as fractions of the shot;
- `faded=0.45`: opacity of what has already been travelled;
- `sides={"Nice": "t", …}`: where to write a name around its dot, to avoid an overlap: "r" right (the default),
  "l" left, "t" top, "b" bottom;
- `title_at=(0.05, 0.11)`: position of the title of the day, as fractions of the image;
- `curve=0.10`: how much the legs are bent (0 = straight);
- `labels`, `relief`, `decor`, `rivers`, `margin` (0.16 here), `paper` (True here): as for `LightMap`. The `decor`
  drawings are all there from the start.
The former French names still work: `quand`, `pale`, `cotes` (with "d", "g", "h", "b"), `titre_en`, `courbe`, the
day "tout", and the class name `Itineraire`.

Data: the Natural Earth coastline in `data/cotes` (see `light_map`). The background is computed once per
image size, when the first image is drawn.

The same idea with drawings, in the miniature style: `styles/kapa.py`, class `Trajet`.
"""

import cv2
import numpy as np

from atelier.core.engine import ecrire, largeur
from atelier.core.photos import coller
from atelier.maps import map_labels, markers, route_line as route
from atelier.maps.light_map import PAPER_HALO, PAPER_INK, WHITE, LightMap, french_keywords

# ---------- colours (blue, green, red)
RED = np.array((42, 58, 168), np.float32)  # the route, the stage dots
BRIGHT_RED = (42, 58, 200)  # the moving dot
INK = PAPER_INK  # names and title
CREAM = np.array(PAPER_HALO, np.float32)  # halo under the names
COUNTRY_INK, SEA_INK = (70, 88, 110), (120, 92, 60)

# ---------- sizes, as fractions of the image height
NAME_SIZE, LABEL_SIZE = 0.044, 0.040
DAY_TITLE = (("lum", 0.062, 0.0), ("ital", 0.050, 0.062), ("ital", 0.038, 0.112))  # title, subtitle, date: font, size, shift downwards
DASH_STEP, DASH_WIDTH = 0.030, 0.009
DOT_RADIUS, DOT_HALO_RADIUS, MOVING_DOT_RADIUS = 0.008, 0.013, 0.015

POINTS_PER_LEG = 90
NEVER = 9.0  # "time of appearance" of what does not appear during the shot (the drawing goes from 0 to 1)
WHOLE_TRIP = ("all", "tout")  # values of `day` that show the whole trip
SIDES = {"r": "d", "l": "g", "t": "h"}  # English side letters -> the French ones used below ("b" is the same)


def _cover(o, mask, colour, opacity):
    """background o covered with the colour where the mask (0 to 1) says so"""
    return o * (1 - mask * opacity) + colour * mask * opacity


class RouteMap(LightMap):
    """the fixed map of a trip, where a dot draws the route of the day (or the whole route) as a dotted line"""

    forme = "carte"  # kind of shot, read by the checks on the variety of shots

    @french_keywords(etapes="stages", jours="days", jour="day", quand="when", pale="faded", cotes="sides", titre_en="title_at", courbe="curve")
    def __init__(self, stages, days, day, when=(0.12, 0.62), faded=0.45, sides=None, title_at=(0.05, 0.11), curve=0.10, **options):
        if "papier" not in options:
            options.setdefault("paper", True)
        if "marge" not in options:
            options.setdefault("margin", 0.16)
        LightMap.__init__(self, stages, "", **options)
        whole = isinstance(day, str) and day in WHOLE_TRIP
        if not whole:
            if day not in range(len(days)):
                raise ValueError(f'day {day!r}: it must be a rank from 0 to {len(days) - 1} in the list of days, or "all"')
            a, b = days[day][3:5]
            if a not in range(len(stages)) or b not in range(len(stages)):
                raise ValueError(f"day {day} ({days[day][0]}): stages {a} to {b}, but the trip has {len(stages)} stages (ranks 0 to {len(stages) - 1})")
        self.days, self.day, self.when, self.faded, self.title_at, self.curve = days, ("all" if whole else day), when, faded, title_at, curve
        self.sides = {name: SIDES.get(side, side) for name, side in (sides or {}).items()}
        self._prepared = {}  # {(W, H): computed background}

    def _leg(self, P, i):
        """the route from stage i to the next: a line of points, slightly bent, to one side then the other"""
        return route.arc(P[i], P[i + 1], route.alternate(i, self.curve), POINTS_PER_LEG)

    def _dashes(self, W, H, L):
        """regular dashes along the line L, drawn twice as large then reduced: a mask from 0 to 1"""
        m = np.zeros((H * 2, W * 2), np.uint8)
        step = H * DASH_STEP
        e = max(2, int(H * DASH_WIDTH))
        for A, B in route.dashes(L * 2, step, step * 0.55):
            cv2.line(m, (int(A[0]), int(A[1])), (int(B[0]), int(B[1])), 255, e, cv2.LINE_AA)
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255

    def _name(self, W, H, e, p):
        """the name e written on the paper near the dot p: (mask of the pale halo, mask of the letters), from 0 to 1"""
        T = NAME_SIZE
        l = largeur(e, "bask", T) * H
        c = self.sides.get(e, "d")
        dx = H * 0.030
        x = map_labels.beside(p[0], l, c, dx)
        y = p[1] + {"d": 0.014, "g": 0.014, "h": -0.030, "b": 0.056}[c] * H
        x = min(max(x, 0.02 * W), W * 0.98 - l)
        y = min(max(y, 0.06 * H), 0.97 * H)
        m = ecrire(np.zeros((H, W, 3), np.uint8), e, x / W, y / H, T, "bask", centre=False)[..., :1]
        h = map_labels.halo(m, int(H * 0.012) | 1, H * 0.005).astype(np.float32)[..., None] / 255
        return np.clip(h * 1.5, 0, 1) * 0.85, m.astype(np.float32) / 255

    def _bare_map(self, W, H, T0, zone):
        """the background: coastline and relief (the whole-trip view of LightMap, without a camera), decor drawings, names of countries and seas"""
        centre = np.array([W / 2, H / 2])
        o = self._background(W, H, lambda p: np.asarray(p), T0, zone, centre, 1.0)
        for name, (la, lo), ta, *_ in self.decor:
            b, g = markers.drawing(name, max(8, int(H * ta)))
            p = T0([la], [lo])[0]
            coller(o, b, g, int(p[0] - b.shape[1] / 2), int(p[1] - b.shape[0] / 2))
        for txt, (la, lo), *where in self.labels:
            p = T0([la], [lo])[0]
            colour = SEA_INK if where and where[0] in ("sea", "mer") else COUNTRY_INK
            o = ecrire(o, txt, p[0] / W, p[1] / H, LABEL_SIZE, "ital", coul=colour, inter=0.06)
        return o

    def _prepare(self, W, H):
        """everything that does not depend on time, computed once per image size

        Returns (faded, bright, when, L, q, lt): the map with the route already travelled, faded; the same with the
        route of the day, bright; for each pixel, the moment (from 0 to 1 along the route) when it switches from one
        to the other; the route of the day, its cumulated lengths and its total length, to move the dot along it.
        """
        if (W, H) in self._prepared:
            return self._prepared[W, H]
        T0, zone = self._projection(W, H)
        P = T0([e[1][0] for e in self.stages], [e[1][1] for e in self.stages])  # the stages, in pixels
        background = self._bare_map(W, H, T0, zone)
        whole = self.day == "all"
        a, b = (0, len(self.stages) - 1) if whole else self.days[self.day][3:5]  # first and last stages of the bright route
        ink = np.array(INK, np.float32)

        C = [self._leg(P, i) for i in range(a, b)]
        L = np.vstack(C) if C else P[a : a + 1]
        q = route.lengths(L) if len(L) > 1 else np.zeros(1)
        lt = max(q[-1], 1e-6)

        # what has already been travelled (or, for the whole trip, everything): faded
        faded = background.astype(np.float32)
        for i in range(len(P) - 1):
            if whole or i < a:
                faded = _cover(faded, self._dashes(W, H, self._leg(P, i)), RED, self.faded)
        for i in range(len(P)) if whole else range(b + 1):
            if whole or i < a:
                h, m = self._name(W, H, self.stages[i][0], P[i])
                faded = _cover(_cover(faded, h, CREAM, self.faded), m, ink, self.faded)
                markers.dot(faded, P[i], int(H * DOT_RADIUS), tuple(float(v) for v in RED * self.faded + CREAM * (1 - self.faded)))

        # the route of the day: bright, and the moment when each pixel lights up
        bright = faded.copy()
        when = np.full((H, W), NEVER, np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        for j in range(b - a):
            m = self._dashes(W, H, C[j])
            bright = _cover(bright, m, RED, 1.0)
            Y, X = np.where(m[..., 0] > 0.01)
            if len(Y):  # each pixel of the dashes lights up when the dot passes closest to it
                dd = (X[:, None] - C[j][None, :, 0]) ** 2 + (Y[:, None] - C[j][None, :, 1]) ** 2
                when[Y, X] = np.minimum(when[Y, X], q[POINTS_PER_LEG * j + dd.argmin(1)] / lt)
        for i in range(a, b + 1):
            h, m = self._name(W, H, self.stages[i][0], P[i])
            bright = _cover(_cover(bright, h, CREAM, 1.0), m, ink, 1.0)
            markers.dot(bright, P[i], int(H * DOT_RADIUS), tuple(float(v) for v in RED), int(H * DOT_HALO_RADIUS))
            arrival = 0.0 if i == a else q[min(len(q) - 1, POINTS_PER_LEG * (i - a) - 1)] / lt
            z = (h[..., 0] > 0.01) | (m[..., 0] > 0.01) | (np.hypot(xx - P[i][0], yy - P[i][1]) < H * 0.015)
            when[z] = np.minimum(when[z], arrival)  # a name and its dot appear all at once, on arrival
        self._prepared = {(W, H): (faded, bright, when, L, q, lt)}  # a single size is kept: these images are heavy
        return self._prepared[W, H]

    def image(self, t, d, W, H, dessous=None):
        """the image of the map t seconds after the start of a shot of d seconds, W x H pixels"""
        faded, bright, when, L, q, lt = self._prepare(W, H)
        u = min(1.0, t / max(d, 0.1))
        f = min(1.0, max(0.0, (u - self.when[0]) / self.when[1]))  # fraction of the route already drawn
        al = np.clip((f * 1.04 - when) / 0.03, 0, 1)[..., None]
        o = np.clip(faded * (1 - al) + bright * al, 0, 255).astype(np.uint8)
        k = min(1.0, max(0.0, (u - 0.05) / 0.06)) * (1 - min(1.0, max(0.0, (u - sum(self.when) - 0.04) / 0.06)))  # the dot shows up, then fades on arrival
        if k > 0.05 and len(L) > 1:
            c = tuple(int(v * 16) for v in route.point_at(L, q, f * lt))
            r = H * MOVING_DOT_RADIUS * k
            cv2.circle(o, c, int(r * 1.45 * 16), WHITE, -1, cv2.LINE_AA, 4)
            cv2.circle(o, c, int(r * 16), BRIGHT_RED, -1, cv2.LINE_AA, 4)
        if self.day != "all":
            x, y = self.title_at
            for txt, (font, size, dy) in zip(self.days[self.day][:3], DAY_TITLE):
                if txt:
                    o = ecrire(o, txt, x, y + dy, size, font, coul=INK, inter=0.05 if font == "lum" else 0.0, centre=False)
        return o


Itineraire = RouteMap  # former name
