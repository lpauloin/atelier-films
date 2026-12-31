"""Embroidered map: the land filled with stitches inside the real coastline, the route sewn in backstitch behind a needle, an embroidery hoop as magnifier.

    Drawing(stages, journey, …)       the map itself: stops, route, projection, hoop, rivers, relief, motifs
    EmbroideredMap(map_page, de, a)   one shot of it: the legs before `de` are already sewn, the legs `de`..`a` get sewn
    cloth(drawing, W, H)              everything that does not move, computed once: cloth, land, sea, hoop, motifs
    land_stitches, sea_stitches, bent_leg, backstitch, knot, word: the pieces

The stitches themselves come from `textures.embroidery`. Shared map code used: `coastlines.rings` (the coast),
`projection.Equirectangular.inverse` (pixel -> degrees, for the main map and for the hoop), `route_line.lengths`
and `point_at` (stitches at even steps along a leg). Kept local, because the pixels depend on it: the forward
projection (its products are in another order than the shared one), the land mask (drawn in sixteenths of a
pixel, clipped at 9000), the legs (quadratic Bezier, not the shared sine arc), the backstitch (a whole number of
periods per leg, with a phase).

Everything is laid out for a 1280 x 720 frame and scaled by H / 720. What belongs to one film (which cloth, which
sheet of motifs, the projection, the rectangle embroidered, the coast read) is the JSON `examples/maps/embroidered_south.json`,
the default of `Drawing`; the stops and the route are given by the montage.
"""

import functools
import json
import math

import cv2
import numpy as np

from atelier import paths, project
from atelier.maps import coastlines
from atelier.textures import embroidery
from atelier.maps import route_line as route
from atelier.maps.projection import Equirectangular
from atelier.textures import noise

SAMPLE = paths.ROOT + "/examples/maps/embroidered_south.json"
THREAD = (38, 30, 190)  # red silk (BGR)
GOLD_THREAD = (50, 150, 205.0)
_SAMPLE = object()  # "the value of the sample"


@functools.lru_cache(4)
def frame(file=SAMPLE):
    """The layout of an embroidered map read from a JSON file: cloth, motifs, star, round_motifs, centre, xy, scale, west, coast_zone, frame, title_width."""
    d = json.load(open(file, encoding="utf-8"))
    for k in ("star", "centre", "xy", "coast_zone", "frame", "round_motifs"):
        d[k] = None if d.get(k) is None else tuple(d[k])
    return d


def _mix(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the drawing
class Drawing:
    """The drawing of the map, shared by all its appearances. Screen coordinates are those of a 1280 x 720 frame.

    stages   the stops: [dict(vi = name, short = short name written on the map, pos = (lat, lon), name = (dx, dy) offset
             of the name from its knot, magnifier = True when the stop is read inside the hoop (name_inset = offset of its name
             there; both = True: named on the main map too), motifs = [(index in the sheet, x, y, size)])]
    journey  sequence of stop indices; flights = {(i, j)}: legs flown by plane (gold thread)
    bordered_cloth   bordered cloth, motifs = sheet of 3 x 3 drawings on white (pictures of the film); star = (x, y, r, dx),
             fractions of the sheet: a watermark to erase
    centre, xy, scale   projection: the point (lat, lon) `centre` is at the pixel `xy`, one degree of latitude = `scale` pixels
    magnifier   the hoop that magnifies a region: (lat, lon, scale, x, y, radius)
    rivers  rivers, [[(lat, lon), …]]; relief = [(ridge [(lat, lon), …], height, spread in degrees)]
    west    longitude where the land stitches thin out towards the west (None: nowhere)
    labels [(text, x, y, size)]: words sewn on the map (a sea, a country)

    Arguments left out take the values of `frame()` (the sample `examples/maps/embroidered_south.json`), which also
    gives the zone of the coastline read, the rectangle of cloth that is embroidered and the motifs set in a medallion.
    A theme gives the pictures: `picture`, `enlarge`, `cut_out`, and `cache` to keep the drawing on disk.
    """

    land = ((128, 176, 150.0), (112, 178, 206.0), (104, 138, 92.0))  # stitches of the plains, the hills, the heights (BGR)
    coast = (128, 98, 52.0)
    sea = (190, 152, 104.0)
    river = (196, 158, 96.0)

    def __init__(
        s,
        stages,
        journey,
        flights=(),
        bordered_cloth=_SAMPLE,
        motifs=_SAMPLE,
        centre=_SAMPLE,
        xy=_SAMPLE,
        scale=_SAMPLE,
        magnifier=None,
        rivers=(),
        relief=(),
        west=_SAMPLE,
        labels=(),
        star=_SAMPLE,
        sample=None,
    ):
        d = sample or frame()
        own = lambda v, key: d[key] if v is _SAMPLE else v  # noqa: E731
        s.e, s.tr, s.flights, s.bordered_cloth, s.mo, s.c, s.xy, s.scale, s.lo, s.fl, s.re, s.ou, s.me, s.et = (
            stages,
            journey,
            set(flights),
            own(bordered_cloth, "cloth"),
            own(motifs, "motifs"),
            own(centre, "centre"),
            own(xy, "xy"),
            own(scale, "scale"),
            magnifier,
            rivers,
            relief,
            own(west, "west"),
            labels,
            own(star, "star"),
        )
        s.zone, s.rect, s.round, s.title_width = d["coast_zone"], d["frame"], d["round_motifs"], d["title_width"]
        s.layout = () if d is frame() else (s.zone, s.rect, s.round, s.title_width)  # joins the key of the cached drawing

    # ---- what a theme gives
    def picture(s, name, star=None):
        """the picture visuals/<name>.png of the film (BGR); star = (x, y, r[, dx]): a watermark to erase"""
        if star:
            raise NotImplementedError("a theme says how a watermark is erased from a picture")
        return cv2.imread(f"{project.D}/visuals/{name}.png")

    def enlarge(s, a, W, H):
        """the picture at the size of the frame"""
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if W < a.shape[1] else cv2.INTER_CUBIC)

    def cut_out(s, a, holes=0.030):
        """a drawing on white -> (colours 0..1, float; opacity 0..1); holes = size of the white holes kept open"""
        raise NotImplementedError("a theme says how a drawing is cut out of its white sheet")

    def cache(s, name, key, make):
        """make() -> dict of arrays; a theme may keep it on disk under (name, key)"""
        return make()

    # ---- projections
    def projection(s):
        """the main map as a shared projection (used for pixels -> degrees)"""
        return Equirectangular(s.c[0], s.c[1], s.scale, s.xy[0], s.xy[1])

    def magnifier(s):
        """the map inside the hoop"""
        return Equirectangular(s.lo[0], s.lo[1], s.lo[2], s.lo[3], s.lo[4])

    def proj(s, la, lo):
        """(lat, lon) -> pixel of the main map; the order of the products is kept from the first film: the last bit of a stitch position depends on it"""
        return s.xy[0] + (lo - s.c[1]) * s.scale * math.cos(math.radians(s.c[0])), s.xy[1] - (la - s.c[0]) * s.scale

    def proj_inset(s, la, lo):
        """(lat, lon) -> pixel inside the hoop"""
        a, b, k, x, y, r = s.lo
        return x + (lo - b) * k * math.cos(math.radians(a)), y - (la - a) * k


def land_stitches(B, C, W, H, proj, zone, seed, width=13.0, step=3.1, coasts=True, west=None):
    """Fills the land with straight stitches in the layer B, then hems the real coastline with satin stitch; -> the land mask.

    proj = C.proj or C.proj_inset (main map or hoop); zone = mask of the cloth that may be embroidered; seed = seed;
    width, step = length and spacing of the stitches; west = longitude where the stitches thin out.
    """
    k = H / 720
    r = np.random.default_rng(seed)
    A = coastlines.rings(*C.zone)
    m = np.zeros((H, W), np.uint8)
    L = []
    for a in A:
        q = np.array([proj(la, lo) for lo, la in a], np.float64) * k
        L.append(q)
        cv2.fillPoly(m, [np.int32(np.clip(q, -9000, 9000) * 16)], 255, cv2.LINE_AA, 4)
    m = cv2.min(m, zone)
    degrees = (C.projection() if proj == C.proj else C.magnifier()).inverse
    inv = lambda x, y: degrees(x / k, y / k)  # noqa: E731
    green, gilded, jade = (np.array(c) for c in C.land)
    y = 0.0
    while y < H:
        x = -r.uniform(0, width) * k
        while x < W:
            l = width * k * r.uniform(0.7, 1.35)
            xc = x + l / 2
            if 0 <= xc < W and m[int(y), int(xc)] > 127:
                la, lo = inv(xc, y)
                h = sum(a * math.exp(-min(((la - p) ** 2 + (lo - q) ** 2) for p, q in li) / la_**2) for li, a, la_ in C.re)
                h = min(1.0, h + r.uniform(-0.08, 0.08))
                c = green * (1 - min(1, h * 1.6)) + gilded * min(1, h * 1.6)
                c = c * (1 - max(0, h - 0.5) * 1.6) + jade * max(0, h - 0.5) * 1.6
                f = 1.0 if west is None else min(1.0, max(0.0, (lo - west) / 1.3 + 0.1))
                if r.random() < f:
                    an = -0.42 + 0.5 * math.sin(la * 2.1 + lo * 1.3)
                    dx, dy = math.cos(an) * l / 2, math.sin(an) * l / 2
                    B.stitch(
                        (xc - dx), (y - dy), (xc + dx), (y + dy), c * r.uniform(0.88, 1.10), step * 0.92 * k, 0.10 + 0.62 * (y / H) + r.uniform(0, 0.06), 0.5
                    )
            x += l * 0.80
        y += step * k * 0.86
    if coasts:
        for q in L:
            s_ = 0.0
            remaining = 0.0
            for (x0, y0), (x1, y1) in zip(q[:-1], q[1:]):
                d = math.hypot(x1 - x0, y1 - y0)
                p = 2.5 * k
                if d < 1e-6:
                    continue
                nx, ny = -(y1 - y0) / d, (x1 - x0) / d
                u = remaining
                while u < d:
                    x, y = x0 + (x1 - x0) * u / d, y0 + (y1 - y0) * u / d
                    u += p
                    if 0 <= x < W and 0 <= y < H and zone[int(y), int(x)] > 127 and (west is None or inv(x, y)[1] > west):
                        B.stitch(
                            x - nx * 1.9 * k,
                            y - ny * 1.9 * k,
                            x + nx * 1.5 * k + r.uniform(-0.6, 0.6) * k,
                            y + ny * 1.5 * k + r.uniform(-0.6, 0.6) * k,
                            np.array(C.coast) * r.uniform(0.9, 1.25),
                            1.9 * k,
                            0.02 + 0.80 * y / H,
                            0.9,
                        )
                remaining = u - d
    return m


def sea_stitches(B, m, W, H, zone, k, bare_box=None, colour=(190, 152, 104.0)):
    """Sews small waves in the layer B where the mask m is sea, away from the coast; bare_box = (x0, y0, x1, y1), 720-line pixels: a rectangle left bare."""
    r = np.random.default_rng(8)
    far = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5) / k
    y = 0
    for j, y in enumerate(np.arange(10 * k, H, 17 * k)):
        x = (j % 2) * 16 * k
        while x < W:
            yy = y + 3.2 * k * math.sin(x / k * 0.055 + j)
            X, Y = int(min(W - 1, x + 5 * k)), int(min(H - 1, max(0, yy)))
            if bare_box and bare_box[0] * k < x < bare_box[2] * k and bare_box[1] * k < yy < bare_box[3] * k:
                x += 17 * k
                continue
            if zone[Y, X] > 127 and m[Y, X] < 10 and 13 < far[Y, X] < 400:
                y2 = y + 3.2 * k * math.sin((x / k + 11) * 0.055 + j)
                B.stitch(x, yy, x + 11 * k, y2, np.array(colour) * r.uniform(0.92, 1.1) + 18, 1.5 * k, 0.05 + 0.8 * Y / H, 0.5)
            x += 17 * k


_DRAWN = {}  # the drawings of this process, by key


def cloth(C, W, H):
    """Everything fixed on the map C at W x H: cloth, land and sea (with the order of the stitches), hoop, motifs ready to sew. -> dict of arrays, kept."""
    cl = (repr(C.e), C.bordered_cloth, C.mo, C.c, C.xy, C.scale, C.lo, repr(C.fl), repr(C.re), C.ou, W, H, *C.layout)
    if cl in _DRAWN:
        return _DRAWN[cl]

    def make():
        k = H / 720
        s = C.picture(C.bordered_cloth)
        s = C.enlarge(s, W, H).astype(np.float32)
        zone = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = C.rect
        cv2.rectangle(zone, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), 255, -1)
        lo = C.lo
        X, Y, R = lo[3] * k, lo[4] * k, lo[5] * k
        z1 = zone.copy()
        cv2.circle(z1, (int(X), int(Y)), int(R + 24 * k), 0, -1)
        z2 = np.zeros((H, W), np.uint8)
        cv2.circle(z2, (int(X), int(Y)), int(R), 255, -1, cv2.LINE_AA)

        def fl(B, pr, z, ep):
            r = np.random.default_rng(2)
            for f in C.fl:
                q = np.array([pr(*p) for p in f]) * k
                u = route.lengths(q)
                n = int(u[-1] / (3.0 * k))
                ti = np.linspace(0, u[-1], n)
                x = np.interp(ti, u, q[:, 0]) + np.sin(ti / k * 0.09) * 3 * k
                y = np.interp(ti, u, q[:, 1]) + np.sin(ti / k * 0.07) * 3 * k
                for i in range(0, n - 3, 2):
                    for d in (-ep, 0, ep):
                        a, b = int(x[i]), int(y[i])
                        if 0 <= a < W and 0 <= b < H and z[b, a] > 127:
                            B.stitch(
                                x[i] + d * k * 0.6,
                                y[i] + d * k,
                                x[i + 3] + d * k * 0.6,
                                y[i + 3] + d * k,
                                np.array(C.river) * r.uniform(0.9, 1.12),
                                2.0 * k,
                                0.4 + 0.5 * i / n,
                                0.6,
                            )

        B = embroidery.Layer(W, H)
        m = land_stitches(B, C, W, H, C.proj, z1, 4, west=C.ou)
        sea_stitches(B, m, W, H, z1, k, (0, 0, C.title_width, C.lo[4] - C.lo[5]), C.sea)
        fl(B, C.proj, z1, 1.0)
        G = B.done()
        B = embroidery.Layer(W, H)
        m = land_stitches(B, C, W, H, C.proj_inset, z2, 6, width=15.0, step=3.3)
        sea_stitches(B, m, W, H, z2, k, colour=C.sea)
        fl(B, C.proj_inset, z2, 2.0)
        T = B.done()
        # the embroidery hoop: lighter stretched silk, wooden ring and its screw
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot(xx - X, yy - Y)
        tb = np.zeros((H, W, 4), np.float32)
        so = s[int(300 * k) : int(420 * k), int(400 * k) : int(700 * k)].reshape(-1, 3).mean(0)
        a = np.clip(R + 1 - d, 0, 1)
        f = so * 1.03 * (1 - 0.10 * (d / R) ** 4)[..., None] + (noise.cells01(W, H, 2, 91)[..., None] - 0.5) * 7
        tb[..., :3] = f * a[..., None]
        tb[..., 3] = a
        w = 15 * k
        q = (d - R) / w
        an = np.arctan2(yy - Y, xx - X)
        g = np.sqrt(np.clip(1 - (2 * q - 1) ** 2, 0, 1))
        gr = noise.cells01(W, H, 3, 92) * 0.1 + 0.08 * np.sin(d * 2.1 / k + 3 * np.sin(an * 3))
        lum = 0.52 + 0.55 * g * (0.72 + 0.28 * np.cos(an + 2.2)) + gr
        bo = np.stack([88 * lum, 142 * lum, 196 * lum], -1)
        a = np.clip(np.minimum(d - R + 0.5, R + w - d + 0.5), 0, 1)
        tb[..., :3] = tb[..., :3] * (1 - a[..., None]) + bo * a[..., None]
        tb[..., 3] = np.maximum(tb[..., 3], a)
        a = np.clip(1.4 - np.abs(q - 0.5) * w / k, 0, 1) * 0.55 * (d > R)
        tb[..., :3] *= (1 - a)[..., None]
        v = np.zeros((H, W), np.uint8)
        cv2.rectangle(v, (int(X - 11 * k), int(Y - R - 30 * k)), (int(X + 11 * k), int(Y - R - 11 * k)), 255, -1)
        v = cv2.GaussianBlur(v, (0, 0), 0.8).astype(np.float32) / 255
        c = np.stack([110 + 90 * np.sin((xx - X) / k * 0.28 + 1.5)] * 3, -1) * np.array((0.62, 0.86, 1.0))
        tb[..., :3] = tb[..., :3] * (1 - v[..., None]) + c * v[..., None]
        tb[..., 3] = np.maximum(tb[..., 3], v)
        r = dict(s=s, tb=tb.astype(np.float16), **{"g" + n: v for n, v in G.items()}, **{"t" + n: v for n, v in T.items()})
        r["shade"] = cv2.GaussianBlur((tb[..., 3] > 0.5).astype(np.float32), (0, 0), 9 * k)
        M = C.picture(C.mo, C.et).astype(np.float32)
        h = M.shape[0] // 3
        rg = np.random.default_rng(1)
        for i, e in enumerate(C.e):
            for j, (mo, x, y, ta) in enumerate(e.get("motifs", ())):
                a = M[(mo // 3) * h : (mo // 3) * h + h, (mo % 3) * h : (mo % 3) * h + h]
                a, pl = C.cut_out(a, holes=0 if mo in C.round else 0.030)
                x0, y0, w0, h0 = cv2.boundingRect((pl > 0.2).astype(np.uint8))
                a, pl = a[y0 : y0 + h0, x0 : x0 + w0], pl[y0 : y0 + h0, x0 : x0 + w0]
                z = ta * k / max(w0, h0)
                sz = (max(4, int(w0 * z)), max(4, int(h0 * z)))
                a = cv2.resize(a, sz, interpolation=cv2.INTER_AREA)
                a = np.clip(a + (a - cv2.GaussianBlur(a, (0, 0), 1.2)) * 0.5, 0, 1)
                pl = np.clip(cv2.resize(pl, sz, interpolation=cv2.INTER_AREA), 0, 1)
                od = np.full((sz[1], sz[0]), 9, np.float32)
                ha = 4
                g4 = cv2.resize(a, None, fx=ha, fy=ha, interpolation=cv2.INTER_CUBIC)
                br = g4.copy()
                im_ = cv2.GaussianBlur(a, (0, 0), 0.7)
                for _ in range(int(sz[0] * sz[1] / (3.2 * k * k))):
                    px, py = rg.uniform(0, sz[0] - 1), rg.uniform(0, sz[1] - 1)
                    l = 3.3 * k
                    t = 0.72 * py / sz[1] + 0.18 * px / sz[0] + rg.uniform(0, 0.1)
                    an = -0.5 + 0.9 * math.sin(px / sz[0] * 4 + py / sz[1] * 3)
                    dx, dy = math.cos(an) * l, math.sin(an) * l
                    c = im_[int(py), int(px)]
                    q = lambda x, y: (int(x * ha * 16), int(y * ha * 16))
                    cv2.line(od, (int(px - dx), int(py - dy)), (int(px + dx), int(py + dy)), float(t), max(2, int(2.2 * k)))
                    for d_, f_, e_ in ((0.28, 0.62, 1.7), (0.0, rg.uniform(0.92, 1.08), 1.25), (-0.22, 1.22, 0.45)):
                        cv2.line(
                            br,
                            q(px - dx, py - dy + d_ * k),
                            q(px + dx, py + dy + d_ * k),
                            tuple(float(v) for v in np.minimum(1.0, c * f_ + (0.05 if f_ > 1.2 else 0))),
                            max(1, int(e_ * k * ha)),
                            cv2.LINE_AA,
                            4,
                        )
                a = np.clip(cv2.resize(br, sz, interpolation=cv2.INTER_AREA) * 0.72 + a * 0.28, 0, 1)
                if mo in C.round:  # a motif drawn in a square: round medallion, edged with a gold cord
                    yy_, xx_ = np.mgrid[0 : sz[1], 0 : sz[0]].astype(np.float32)
                    r_ = min(sz) / 2 - 1
                    d_ = r_ - np.hypot(xx_ - sz[0] / 2 + 0.5, yy_ - sz[1] / 2 + 0.5)
                    pl = np.clip(d_ + 0.5, 0, 1)
                    b_ = np.clip(3.6 * k - d_ + 0.5, 0, 1)[..., None]
                    q_ = np.clip(d_ / (3.6 * k), 0, 1)
                    to = 0.62 + 0.42 * np.sin(q_ * math.pi) + 0.16 * np.sin(np.arctan2(yy_ - sz[1] / 2, xx_ - sz[0] / 2) * 46 + q_ * 4)
                    a = np.clip(a * (1 - b_) + np.array((0.34, 0.66, 0.84), np.float32) * to[..., None] * b_, 0, 1)
                od[od > 8] = 0.95
                r[f"m{i}_{j}"] = np.dstack([a * 250 * 0.985, pl, od]).astype(np.float32)
        return r

    z = C.cache("map", cl, make)
    z["tb"] = z["tb"].astype(np.float32)
    _DRAWN[cl] = z
    return z


@functools.lru_cache(200)
def word(txt, size, colour, name, outline=None):
    """a word in satin stitch (see `embroidery.satin_word`), kept"""
    return embroidery.satin_word(txt, size, colour, name, outline=outline)


def bent_leg(P, Q, direction=1.0, sag=0.10):
    """The leg from P to Q as 160 points of a slightly bent curve (a quadratic Bézier): sag = sag as a fraction of the distance, direction = its side."""
    P, Q = np.array(P, float), np.array(Q, float)
    d = Q - P
    n = np.array((-d[1], d[0]))
    C = (P + Q) / 2 + n * sag * direction
    t = np.linspace(0, 1, 160)[:, None]
    return (1 - t) ** 2 * P + 2 * t * (1 - t) * C + t**2 * Q


class EmbroideredMap:
    """One appearance of the map `map_page` (a `Drawing`): it shows the route already sewn and sews the legs `de` to `a` (ranks in its `journey`).

    sew = True: the land itself is embroidered at the start; titles = [(title, subtitle)], one per leg sewn (the
    same pair repeated: a title that stays).
    """

    thread = THREAD  # BGR
    gold_thread = GOLD_THREAD  # the legs flown
    link = (84, 118, 168)  # dotted circle and lines between the map and its hoop
    label_style = ((150, 112, 62), "ital")  # colour and font of the words sewn on the map
    stop_names = ((58, 38, 30), "bask", (222, 236, 242))  # … of the stops, and their pale outline
    title = ((36, 30, 150), "bask")
    subtitle = ((92, 62, 40), "ital")

    def __init__(s, map_page, de, a, sew=False, titles=None):
        s.C, s.de, s.a, s.sew, s.ti = map_page, de, a, sew, titles

    form = "Map"

    def base(s, W, H):
        return None

    def legs(s, W, H):
        C, k = s.C, H / 720
        L = []
        for i, (p, q) in enumerate(zip(C.tr[:-1], C.tr[1:])):
            A, B = C.e[p], C.e[q]
            flight = (p, q) in C.flights
            tb = bool(A.get("magnifier") and B.get("magnifier"))
            sg = 1 if (i % 2 == 0) else -1
            cr = 0.16 if flight else 0.09
            Lm = bent_leg(C.proj(*A["pos"]), C.proj(*B["pos"]), sg, cr) * k
            Ll = bent_leg(C.proj_inset(*A["pos"]), C.proj_inset(*B["pos"]), sg, cr) * k if tb else None
            L.append((Lm, Ll, flight, p, q))
        return L

    def image(s, t, d, W, H, under=None):
        C, k = s.C, H / 720
        Z = cloth(C, W, H)
        g = lambda p: {n: Z[p + n] for n in ("c", "a", "o", "om")}
        t = max(0.0, t - 0.1)
        T0 = 1.55 if s.sew else 0.35
        e0 = min(9.0, t / 1.6 if s.sew else 9.0)
        o = Z["s"].astype(np.float32).copy()
        o = embroidery.lay(o, g("g"), e0)
        o *= (1 - 0.42 * np.roll(Z["shade"], (int(7 * k), int(5 * k)), (0, 1)))[..., None]
        o = o * (1 - Z["tb"][..., 3:]) + Z["tb"][..., :3]
        o = embroidery.lay(o, g("t"), e0)

        def stitch_word(e, *a):
            nonlocal o
            o = embroidery.put_word(o, *a, e=e)

        for txt, x, y, ta in C.me:
            stitch_word(min(1.0, t / 1.0) if s.sew else 1.0, word(txt, int(ta * k), *s.label_style), x * k, y * k)
        x, y, R = C.lo[3] * k, C.lo[4] * k, C.lo[5] * k
        mx, my = [v * k for v in C.proj(C.lo[0], C.lo[1])]
        r2 = R * C.scale / C.lo[2]
        line = lambda im, P, c, ep: [
            cv2.line(im, tuple(int(v * 16) for v in P[i]), tuple(int(v * 16) for v in P[min(len(P) - 1, i + 1)]), c, ep, cv2.LINE_AA, 4)
            for i in range(0, len(P) - 1, 2)
        ]
        c = np.stack([mx + r2 * np.cos(np.linspace(0, 2 * math.pi, 61)), my + r2 * np.sin(np.linspace(0, 2 * math.pi, 61))], 1)
        ep = embroidery.line_width(1, k)
        bc = s.link
        if e0 > 0.6:
            line(o, c, bc, ep)
            for sg in (-1, 1):
                a0 = math.radians(90 * sg)
                th = np.linspace(0, 1, 34)[:, None]
                P0 = np.array((x + (R + 16 * k) * math.cos(a0 * 0.62), y + (R + 16 * k) * math.sin(a0 * 0.62)))
                P1 = np.array((mx + r2 * math.cos(math.radians(180 - 62 * sg)), my + r2 * math.sin(math.radians(180 - 62 * sg))))
                line(o, P0 * (1 - th) + P1 * th, bc, ep)
        L = s.legs(W, H)
        n = max(1, s.a - s.de)
        weights = [0.55 + 0.45 * min(1.0, np.hypot(*(l[0][-1] - l[0][0])) / (200 * k)) for l in L[s.de : s.a]]
        tot = sum(weights) or 1
        end = d - 0.5 - 1.35
        duration = max(0.5, end - T0)
        av = []
        q = T0
        for p in weights:
            av.append((q, q + duration * p / tot))
            q += duration * p / tot
        head = None
        seen = {}
        seen[C.tr[0]] = 9.0
        for i, l in enumerate(L[: s.a]):
            if i < s.de:
                e = 1.0
                seen[l[4]] = 9.0
            else:
                a, b = av[i - s.de]
                e = min(1.0, max(0.0, (t - a) / (b - a) * 1.12))
                if e >= 1 or t > b:
                    seen[l[4]] = max(seen.get(l[4], 0), t - a - (b - a) / 1.12)
            if e <= 0:
                continue
            pale = i < s.de
            for w, P in enumerate((l[0], l[1])):
                if P is None:
                    continue
                h = backstitch(o, P, e, k, l[2], pale, w == 1, s.thread, s.gold_thread)
                if h is not None and i >= s.de and e < 1:
                    head = (h, w == 1) if (w == 1 or l[1] is None) else head
        for i, E in enumerate(C.e):
            v = seen.get(i)
            for j, (mo, mx_, my_, ta) in enumerate(E.get("motifs", ())):
                if v is None:
                    continue
                m = Z[f"m{i}_{j}"]
                h, w = m.shape[:2]
                X, Y = int(mx_ * k - w / 2), int(my_ * k - h / 2)
                a = m[..., 3] * (m[..., 4] < v / 0.9)
                r = o[Y : Y + h, X : X + w]
                om = cv2.GaussianBlur(a, (0, 0), 1.6 * k)
                r *= (1 - 0.30 * np.roll(om, (int(2 * k), int(1.5 * k)), (0, 1)))[..., None]
                r[:] = _mix(r, m[..., :3], a)
            if v is None and not (s.sew and i == C.tr[0]):
                continue
            for pr, ok, ta, key in ((C.proj, not E.get("magnifier") or E.get("both"), 41, "name"), (C.proj_inset, E.get("magnifier"), 38, "name_inset")):
                x, y = (c_ * k for c_ in pr(*E["pos"]))
                if E.get("magnifier") or ok:
                    knot(o, x, y, (5.2 if ok or pr == C.proj_inset else 2.6) * k, s.thread)
                if ok:
                    dx, dy = E.get(key, (0, -24))
                    stitch_word(min(1.0, (v or 0) / 0.55), word(E.get("short", E["vi"]), int(ta * k), *s.stop_names), x + dx * k, y + dy * k)
        # the main title, embroidered, always in the same place
        c_ = max([i for i in range(s.de, s.a) if t > av[i - s.de][0] + 0.55 * (av[i - s.de][1] - av[i - s.de][0])], default=None)
        ti = s.ti[min(len(s.ti) - 1, max(0, (c_ if c_ is not None else s.de) - s.de))] if s.ti else None
        if ti:
            e = (
                min(1.0, max(0.0, (t - 0.35) / 0.8))
                if len(set(s.ti)) == 1
                else min(1.0, max(0.0, (t - (av[s.ti.index(ti)][0] if s.ti.index(ti) else 0.35)) / 0.7))
            )
            stitch_word(e, word(ti[0], int(60 * k), *s.title), C.lo[3] * k, (C.lo[4] - C.lo[5] - 104) * k)
            stitch_word(e, word(ti[1], int(37 * k), *s.subtitle), C.lo[3] * k, (C.lo[4] - C.lo[5] - 54) * k)
        o = _u8(o)
        if head:
            (x, y, an, u), tb = head
            lift = 5 + 15 * abs(math.sin(u * math.pi))
            X, Y = x + math.cos(an) * 12 * k, y + math.sin(an) * 12 * k - lift * k * 0.5
            length = 78 * k
            an2 = an if abs(math.cos(an)) > 0.25 else an + 0.35
            ex, ey = X - math.cos(an2) * length * 0.92, Y - math.sin(an2) * length * 0.92
            nx, ny = -math.sin(an2), math.cos(an2)
            q = np.linspace(0, 1, 26)[:, None]
            B = 24 * k
            P = (
                (1 - q) ** 3 * np.array((x, y))
                + 3 * q * (1 - q) ** 2 * np.array((x + nx * B * 0.9, y + ny * B * 0.9 + 5 * k))
                + 3 * q**2 * (1 - q) * np.array((ex + nx * B * 1.3 - math.cos(an2) * 26 * k, ey + ny * B * 1.3 + 8 * k))
                + q**3 * np.array((ex, ey))
            )
            pt = np.int32(P * 16)
            om = o.copy()
            cv2.polylines(om, [pt + np.int32((3 * k * 16, 6 * k * 16))], False, (60, 60, 70), embroidery.line_width(2, k), cv2.LINE_AA, 4)
            o = cv2.addWeighted(om, 0.4, o, 0.6, 0)
            cv2.polylines(o, [pt], False, tuple(int(v * 0.7) for v in s.thread), embroidery.line_width(2, k), cv2.LINE_AA, 4)
            cv2.polylines(o, [pt], False, tuple(int(min(255, v * 1.15 + 12)) for v in s.thread), embroidery.line_width(1, k), cv2.LINE_AA, 4)
            o = embroidery.needle(o, X, Y, an2, length, lift * k, t)
        return o


def backstitch(o, P, e, k, flight, pale, big, thread=THREAD, gold=GOLD_THREAD):
    """Backstitch along the line P, sewn up to the fraction e, drawn on o; -> the head (x, y, angle, phase of the stitch), None once finished.

    k = H / 720; flight: a flight (gold thread, longer and looser stitches); pale: a leg sewn earlier; big: thicker (inside the hoop).
    The stitches divide the line into a whole number of equal periods.
    """
    u = route.lengths(P)
    step = (15.0 if flight else 11.5) * k
    n = max(2, int(round(u[-1] / step)))
    step = u[-1] / n
    f = lambda s: route.point_at(P, u, s)  # noqa: E731
    c = np.array(gold if flight else thread)
    c = c * 0.72 + np.array((190, 205, 215.0)) * 0.28 if pale else c
    ep = (4.6 if big else 4.1) * k
    m = e * n
    L = lambda a, b, co, w: cv2.line(
        o,
        tuple(int(v * 16) for v in a),
        tuple(int(v * 16) for v in b),
        tuple(float(v) for v in co),
        embroidery.line_width(max(1, int(round(w / k))), k),
        cv2.LINE_AA,
        4,
    )
    for i in range(n):
        if i >= m:
            break
        q = min(1.0, m - i)
        a, b = f((i + 0.10) * step), f((i + 0.10 + (0.52 if flight else 0.80) * q) * step)
        L(a + (0.9 * k, 2.0 * k), b + (0.9 * k, 2.0 * k), np.array((92, 104, 116.0)), ep * 0.9)
        L(a, b, c * 0.62, ep)
        L(a - (0, 0.3 * k), b - (0, 0.3 * k), c, ep * 0.66)
        L(a * 0.75 + b * 0.25 - (0, 0.8 * k), a * 0.3 + b * 0.7 - (0, 0.8 * k), np.minimum(255, c * 1.1 + 70), ep * 0.24)
    if e >= 1:
        return None
    x, y = f(m * step)
    a, b = f(m * step - 2 * k), f(m * step + 5 * k)
    return x, y, math.atan2(b[1] - a[1], b[0] - a[0]), m


def knot(o, x, y, r, thread=THREAD):
    """A knot stitch (small bead of thread) of radius r drawn on o at (x, y): the mark of a stop."""
    z = o.shape[0] / 720
    P = (int(x * 16), int(y * 16))
    q = lambda dx, dy, r_, c: cv2.circle(
        o, (P[0] + int(dx * 16), P[1] + int(dy * 16)), int((max(1, r_ / z) * z + 0.5 * (z - 1)) * 16), tuple(float(v) for v in c), -1, cv2.LINE_AA, 4
    )
    q(r * 0.25, r * 0.5, r * 1.15, (96, 104, 112))
    q(0, 0, r * 1.1, (240, 246, 250))
    q(0, 0, r * 0.82, np.array(thread) * 0.75)
    q(-r * 0.1, -r * 0.15, r * 0.55, thread)
    q(-r * 0.25, -r * 0.32, r * 0.2, (170, 170, 250))
