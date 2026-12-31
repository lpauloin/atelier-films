"""A hand-painted map shown on screen: the camera glides over it and the trip gets painted stage by stage, or a dot travels along it.

The map is a painting made once and kept in the film's `work/` folder: a look paints it with its own vocabulary
(`maps/pictograms.py` holds the drawings of the miniature look) and hands over three images of the same size:

    background    the map before the trip: relief, rivers, title, border
    complete      the same with every stage of the trip painted (route, drawings, names)
    stage         for each pixel, the number of the stage that painted it (0: none)

`Stages` helps to paint them: one layer per stage, laid on the map with a hand-drawn wobble. Two views show the result:

    PaintedMap    the camera glides from one framing to another (zoom on a logarithmic scale, `map_camera`); the
                  stage of the shot appears through a noise threshold, as if the paint soaked in
    PaintedRoute  a fixed view: a dot travels along the route of the day (or of the whole trip), which is drawn as a
                  dotted line behind it; drawings and names appear when the dot passes them; past days stay, pale

What is specific to one trip is data, read by `load` from a JSON file (the sample: `examples/maps/painted_cappadocia.json`),
in map units (the height of the map is 1, its width 16/9):

    {"places": {name: [route point, foot of its drawing, centre of its name]},
     "route": [[name or [x, y], …] for each stage], "framings": {key: [centre x, centre y, zoom]},
     "links": {stage: [[x, y], …]}, "title_at": [x, y], "enlarged": {text: factor}, "same_as": "another file to complete"}

Shared map code used: `map_camera.log_zoom`, `lerp` and `crop`, `route_line.lengths`, `compose.spline.catmull_rom`.
"""

import json
import os

import cv2
import numpy as np

from atelier import paths
from atelier.compose import spline
from atelier.core import engine
from atelier.core.engine import smooth
from atelier.maps import map_camera
from atelier.maps import route_line as route

SAMPLE = paths.ROOT + "/examples/maps/painted_cappadocia.json"


def _key(k):
    return int(k) if isinstance(k, str) and k.isdigit() else k


def load(file=SAMPLE):
    """The trip described by a JSON file, as a dict: places {name: (route point, foot, name centre)}, route [[name or (x, y)]], framings {key: (cx, cy, zoom)}, links {stage: [(x, y)]}, title_at, enlarged.

    Stage numbers written as text ("1") come back as numbers. "same_as" names another file of the same folder, read first: this one adds to it.
    """
    d = json.load(open(file, encoding="utf-8"))
    out = (
        load(os.path.join(os.path.dirname(file), d["same_as"]))
        if d.get("same_as")
        else dict(places={}, route=[], framings={}, links={}, title_at=None, enlarged={})
    )
    out["places"].update({n: tuple(tuple(p) for p in v) for n, v in d.get("places", {}).items()})
    if "route" in d:
        out["route"] = [[p if isinstance(p, str) else tuple(p) for p in stage] for stage in d["route"]]
    out["framings"].update({_key(k): tuple(v) for k, v in d.get("framings", {}).items()})
    out["links"].update({_key(k): [tuple(p) for p in v] for k, v in d.get("links", {}).items()})
    if "title_at" in d:
        out["title_at"] = tuple(d["title_at"])
    out["enlarged"].update(d.get("enlarged", {}))
    return out


# ---------------------------------------------------------------- painting the map
def tremble(a, S, noise, g=9):
    """The image with a very slight wobble: lines drawn with a ruler become lines drawn by hand. S = height of the map, noise(W, H, cell, seed) = a noise field around 0."""
    H, W = a.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    k = S * 0.0016
    return cv2.remap(
        a, x + noise(W, H, max(4, S // 26), g) * 2 * k, y + noise(W, H, max(4, S // 26), g + 1) * 2 * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


class Stages:
    """Paints the stages of a trip one after the other on a map `o` (the background, modified as the stages are laid).

    st = Stages(background, S, noise)
    layer = st.start()                 # a layer on a key colour: draw the route and the pictograms of the stage on it
    st.lay(1, layer, write_names)      # wobbled, laid on the map; write_names(map) then writes on the map itself
    st.o, st.stage                     # the map so far; the number of the stage that painted each pixel
    """

    KEY = (255, 0, 255)

    def __init__(s, o, S, noise):
        s.o, s.S, s.noise = o, S, noise
        s.stage = np.zeros(o.shape[:2], np.uint8)

    def start(s):
        return np.full(s.o.shape, s.KEY, np.uint8)

    def lay(s, k, layer, write_names=None):
        c = tremble(layer, s.S, s.noise, 20 + k)
        m = np.abs(c.astype(np.int16) - np.array(s.KEY, np.int16)).sum(2) > 90
        m = cv2.erode(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        mm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6)[..., None]
        s.o = (s.o * (1 - mm) + np.where(m[..., None], c, s.o) * mm).astype(np.uint8)
        before = s.o.copy()
        if write_names:
            write_names(s.o)
        d = m | (np.abs(s.o.astype(np.int16) - before.astype(np.int16)).max(2) > 0)
        d = cv2.dilate(d.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        s.stage[d] = k


def kept(folder, stem, paint):
    """The three images of a painted map, painted once by paint() -> (background, complete, stage) and kept as `<folder>/<stem>_a.png`, `_c.png`, `_e.png`."""
    f = f"{folder}/{stem}"
    if not os.path.exists(f + "_c.png"):
        os.makedirs(folder, exist_ok=True)
        a, b, e = paint()
        t = f".{os.getpid()}.png"
        for end, im in (("_a", a), ("_e", e), ("_c", b)):  # the complete map last: its presence says the three are there
            cv2.imwrite(f + end + t, im)
            os.replace(f + end + t, f + end + ".png")
    return cv2.imread(f + "_a.png"), cv2.imread(f + "_c.png"), cv2.imread(f + "_e.png", 0)


# ---------------------------------------------------------------- the camera glides, a stage gets painted
class PaintedMap:
    """The painted map: the camera slowly glides from the framing `de` to the framing `a` (keys of `framings`); the stage `etape` gets painted during the shot (route, drawings, names); stages 1..vu are already there.

    arrive = fraction of the shot at which the camera arrives; quand = (start, duration) of the painting, fractions of the shot.
    A look subclasses it and gives `framings` and `painting(S)`.
    """

    framings = {}  # key: (centre x, centre y, zoom), in map units; zoom 1 = the whole map
    drift = 0.03  # the camera keeps moving in by this much over the shot
    tallest = 4320  # the map is painted three times the height of the frame, up to this

    def __init__(s, de, a, etape=None, vu=None, arrive=0.55, quand=(0.18, 0.42)):
        s.de, s.a, s.etape, s.vu, s.arrive, s.quand = de, a, etape, (vu if vu is not None else ((etape or 1) - 1)), arrive, quand

    def painting(s, S):
        """-> (background, complete, stage of each pixel, soak): the map S pixels high; soak = a noise field 0..1, the order in which the paint appears"""
        raise NotImplementedError

    def frame(s, t, d, W, H):
        """the map as the camera sees it, t seconds into a shot of d seconds"""
        S = min(3 * H, s.tallest)
        A, Cc, E, N = s.painting(S)
        Wm, Hm = A.shape[1], A.shape[0]
        u = min(1.0, t / max(d, 0.1))
        k = engine._va(min(1.0, u / s.arrive)) if s.arrive < 1 else engine._va(u)
        (x0, y0, z0), (x1, y1, z1) = s.framings[s.de], s.framings[s.a]
        z = map_camera.log_zoom(z0, z1, k) * (1 + s.drift * u)
        cx, cy = map_camera.lerp(x0, x1, k), map_camera.lerp(y0, y1, k)
        X0, Y0, X1, Y1 = map_camera.crop(cx * S, cy * S, z, Wm, Hm)
        it = cv2.INTER_AREA if Wm / z > W * 1.05 else cv2.INTER_LINEAR
        a = cv2.resize(A[Y0:Y1, X0:X1], (W, H), interpolation=it)
        c = cv2.resize(Cc[Y0:Y1, X0:X1], (W, H), interpolation=it)
        e = cv2.resize(E[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_NEAREST)
        al = (e <= s.vu).astype(np.float32)
        al[e == 0] = 0
        if s.etape:
            n = cv2.resize(N[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_LINEAR)
            p = smooth((u - s.quand[0]) / s.quand[1])
            al = np.where(e == s.etape, np.clip((p * 1.5 - n) / 0.22, 0, 1), al)
        al = cv2.GaussianBlur(al, (0, 0), 1.2)[..., None]
        return (a * (1 - al) + c * al).astype(np.uint8)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        return s.frame(t, d, W, H)


# ---------------------------------------------------------------- a fixed view, a dot travels along the route
class PaintedRoute:
    """FIXED view of the painted map with a continuous route: the journey advances as a dotted line behind a big dot; each day starts again from the previous day's arrival.

    Past stages stay, pale; the drawings and names of the day appear when the dot passes them. etape = the number of the day, or "tout": the whole
    journey retraced in one stroke. titre = what `title(o, titre, W, H)` lays at the top left; quand = (start, duration) of the journey, fractions of the
    shot; pale = how much of the past stages shows.

    A look subclasses it and gives: `trip` (see `load`: places, route, links), `painting(S)` as for PaintedMap, `dashes(m, P, ep, pas)` that draws
    the dotted line P in the image m, `remember(key, make, size)`, and may override `still_vivid` and `title`.
    """

    trip = None
    ROUTE = (42, 58, 168)  # BGR, the paint of the route
    DOT = ((255, 255, 255), (42, 58, 200))  # its rim and its colour
    tallest = 4320
    samples = 420  # points of the path of the dot

    def __init__(s, etape, titre=None, quand=(0.12, 0.60), pale=0.42):
        s.etape, s.titre, s.quand, s.pale = etape, titre, quand, pale

    def painting(s, S):
        raise NotImplementedError

    def dashes(s, m, P, ep, pas):
        raise NotImplementedError

    def remember(s, key, make, size):
        return make()

    def still_vivid(s, E):
        """mask of what was painted on an earlier day and must stay vivid today (None: nothing)"""
        return None

    def title(s, o, titre, W, H):
        return o

    def path(s, k, H):
        """-> (link with the previous day or None, route of the day), points in pixels"""
        places, stages = s.trip["places"], s.trip["route"]
        xy = lambda p: places[p][0] if isinstance(p, str) else p  # noqa: E731
        jour = [xy(p) for p in stages[k - 1]]
        lien = None
        if k > 1:
            v = xy(stages[k - 2][-1])
            if v != jour[0]:
                lien = [v] + s.trip["links"].get(k, []) + [jour[0]]
        f = lambda P: [(x * H, y * H) for x, y in P] if P else None  # noqa: E731
        return f(lien), f(jour)

    def _prepare(s, W, H):
        A, Cc, E, _ = s.painting(min(2 * H, s.tallest))
        red = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)  # noqa: E731
        a, c = red(A), red(Cc)
        flou = lambda m: red(m.astype(np.float32))[..., None]  # noqa: E731
        RT = np.array(s.ROUTE, np.float32)

        def tirets(P, ep=0.0036, pas=0.012):
            m = np.zeros((H * 2, W * 2, 3), np.uint8)
            s.dashes(m, [(x * 2, y * 2) for x, y in P], H * 2 * ep, H * 2 * pas)
            return red(m[..., 0])[..., None] / 255

        tout = s.etape == "tout"
        K = range(1, len(s.trip["route"]) + 1) if tout else [s.etape]
        deja = s.still_vivid(E)
        deja = np.zeros(E.shape, bool) if deja is None else deja
        passe = flou((E > 0) if tout else ((E > 0) & (E < s.etape) & ~deja))
        base = a * (1 - passe * s.pale) + c * passe * s.pale
        base = base * (1 - flou(deja)) + c * flou(deja)
        for k in range(2, 1 if tout else s.etape):
            l, _ = s.path(k, H)
            if l:
                m = tirets(l) * s.pale
                base = base * (1 - m) + RT * m
        # the path of the dot: pieces put end to end, at steady speed
        mor = []
        for k in K:
            l, j = s.path(k, H)
            mor += [(k, True, l)] if l else []
            mor.append((k, False, j))
        cour = [np.array(spline.catmull_rom(P, 24), np.float32) for _, _, P in mor]
        lon = [float(np.hypot(*np.diff(q, axis=0).T).sum()) for q in cour]
        Lt = np.r_[0, np.cumsum(lon)] / sum(lon)
        L = np.vstack(cour)
        q = route.lengths(L)
        n = s.samples
        R = np.c_[np.interp(np.linspace(0, q[-1], n), q, L[:, 0]), np.interp(np.linspace(0, q[-1], n), q, L[:, 1])]
        y, x = np.mgrid[0 : H // 4, 0 : W // 4].astype(np.float32) * 4

        def instant(u0, u1):
            """for each pixel, when the dot is nearest to it, between the fractions u0 and u1 of the path"""
            qd, best = np.zeros(x.shape, np.float32), np.full(x.shape, 1e9, np.float32)
            for i in range(int(u0 * (n - 1)), int(u1 * (n - 1)) + 1, 2):
                dd = (x - R[i, 0]) ** 2 + (y - R[i, 1]) ** 2
                m = dd < best
                best[m], qd[m] = dd[m], i / (n - 1)
            return cv2.resize(qd, (W, H), interpolation=cv2.INTER_LINEAR)

        cible, quand = base.copy(), np.full((H, W), 9.0, np.float32)
        for (k, lien, P), u0, u1 in zip(mor, Lt[:-1], Lt[1:]):
            t_ = instant(u0, u1)
            m = tirets(P) if lien else flou(E == k)
            if lien:
                cible = cible * (1 - m) + RT * m
            else:
                cible = cible * (1 - m) + c * m
                g = flou(E > k) * tirets(P) if not tout else 0.0 * m  # where a future stage covers the route, it would be cut
                cible = cible * (1 - g) + RT * g
                m = np.maximum(m, g)
            z = m[..., 0] > 0.01
            quand[z] = np.minimum(quand[z], t_[z])
        return base, cible, quand, R

    def base(s, W, H):
        return None

    def _prep(s, W, H):
        return s.remember(("trajet", s.etape, W, H, s.pale), lambda: s._prepare(W, H), 8)  # pale is painted into the base

    def image(s, t, d, W, H, dessous=None):
        base, cible, quand, R = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        f = min(1.0, max(0.0, (u - s.quand[0]) / s.quand[1]))
        al = np.clip((f * 1.04 - quand) / 0.03, 0, 1)[..., None]
        o = np.clip(base * (1 - al) + cible * al, 0, 255).astype(np.uint8)
        k = min(1.0, max(0.0, (u - 0.05) / 0.06)) * (1 - min(1.0, max(0.0, (u - sum(s.quand) - 0.04) / 0.06)))
        if k > 0.05:
            px, py = R[int(round(f * (len(R) - 1)))]
            r = H * 0.015 * k
            q = (int(px * 16), int(py * 16))
            cv2.circle(o, q, int(r * 1.45 * 16), s.DOT[0], -1, cv2.LINE_AA, 4)
            cv2.circle(o, q, int(r * 16), s.DOT[1], -1, cv2.LINE_AA, 4)
        return s.title(o, s.titre, W, H) if s.titre else o
