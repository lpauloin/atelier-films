"""Board-game map: the route of a trip becomes the track of a game of the goose painted on the real map; the game is then played frame by frame for a 3D render.

    track(stages, squares, proj)       the squares at equal spacing along the real route, each stop on a square
    paint_board(output, stages, …)   paints the board (sea, land, coast, border, track, medallions, names) and writes its files
    play(output, board, moves, …)    the pawns and the die of one game, frame by frame, as JSON for blender/maps/board_game.py
    BoardFrames(folder)              the view that replays the frames Blender rendered

Shared code used: `projection.Equirectangular` (the board is a plain map), `coastlines.rings`, `land_mask` and
`band`, `route_line.lengths` and `point_at`, `markers.dot` (medallions), `compose.spline.catmull_rom` (the track),
`text.glyphs.cropped` (numbers and names), `views.sequence.fit`. Kept local, because the pixels depend on it: the
distance to the coast (full size, unscaled), the tint of the sea (64-bit interpolation; `shading.tint` rounds to 32
bits), the latitude of each pixel (32-bit).

A theme gives a `Look`: the palette, the font, how the flat colours are painted with a brush, the sheet of drawings
and how a drawing is pasted. What belongs to one film (where the land changes colour, which part of the poster the
border is cut from) is `examples/maps/board_game.json`; the route, the stops and the names come from the montage.
"""

import functools
import json
import math
import os

import cv2
import numpy as np

from atelier import paths, project
from atelier.compose import spline
from atelier.core.engine import smooth
from atelier.core.photos import paste
from atelier.maps import coastlines, markers
from atelier.maps import route_line as route
from atelier.maps.projection import Equirectangular
from atelier.text import glyphs
from atelier.views import sequence

SAMPLE = paths.ROOT + "/examples/maps/board_game.json"
FACE_UP = {1: (0, 0, 1), 6: (0, 0, -1), 2: (0, 1, 0), 5: (0, -1, 0), 3: (1, 0, 0), 4: (-1, 0, 0)}  # the axis of the die that carries each value


@functools.lru_cache(4)
def sample_layout(file=SAMPLE):
    """What the board takes from a film, read from a JSON file: uplands {from, over} (latitudes over which the land changes colour), border {strip, row, width}."""
    return json.load(open(file, encoding="utf-8"))


class Look:
    """What a theme gives the board: its palette (BGR), its font, its brush, its drawings."""

    red, orange, yellow, turquoise, cream, night, brown = (
        (44, 66, 205),
        (58, 142, 232),
        (82, 192, 244),
        (150, 158, 72),
        (212, 236, 248),
        (52, 34, 28),
        (36, 46, 84),
    )
    sea_levels = (0, 70, 260, 900)  # distance to the coast in pixels,
    sea = ((196, 206, 140), (178, 180, 108), (160, 156, 82), (142, 136, 66))  # and the colour of the sea there
    lowland, upland = (150, 214, 214), (128, 190, 236)
    pale = (205, 222, 230)  # what the squares still to come are mixed with
    pale_ink = (110, 120, 140)
    pale_ring = (170, 190, 214)
    font = "big"  # a font name of the engine (`engine.FONTS`)

    @property
    def squares(s):
        """the colours of the squares, in turn"""
        return [s.red, s.yellow, s.turquoise, s.cream, s.orange]

    @property
    def dark_squares(s):
        """the squares whose number is written in cream"""
        return (s.red, s.turquoise)

    def paint(s, colours, field, size, seed, var):
        """flat colours (H, W, 3) -> painting; field = direction of the brush at each pixel (radians). Here: left flat."""
        return colours

    def picture(s, name):
        """the picture visuals/<name>.png of the film"""
        return cv2.imread(f"{project.D}/visuals/{name}.png")

    def drawings(s, name):
        """the sheet of drawings `name` -> [(bgr, alpha)], cut out"""
        raise NotImplementedError("a theme says how the drawings of the board are cut out of their sheet")

    def put(s, o, img, al, cx, cy, h, ang=0.0, alpha=1.0):
        """pastes the drawing (img, al) on o, centred on (cx, cy), h pixels high, turned by `ang` degrees"""
        raise NotImplementedError("a theme says how a drawing is pasted on the board")


class _Lazy:
    """a list computed the first time one of its items is asked for"""

    def __init__(s, make):
        s.make, s.items = make, None

    def __getitem__(s, i):
        if s.items is None:
            s.items = s.make()
        return s.items[i]


# ---------------------------------------------------------------- the track and the painted board
def track(stages, squares=63, proj=None):
    """The track of the game along the real route: `squares` squares at equal spacing, each stop falling on a square.

    stages = [(name, (lat, lon), [(lat, lon) waypoints passed before reaching it…]), …]; proj(lat, lon) -> pixels.
    -> dict(centres [squares x 2], angles, stations {stop rank: square}, curve = the curve of each leg (a smooth
    line through the stop, the waypoints and the next stop), lengths = length of a square on each leg)
    """
    L = []
    for (n0, a, _), (n1, b, via) in zip(stages[:-1], stages[1:]):
        L.append(spline.catmull_rom([proj(*p) for p in [a, *via, b]], 160, "reflect", "square"))
    lon = np.array([np.hypot(*np.diff(c, axis=0).T).sum() for c in L])
    N = np.maximum(1, np.floor(lon / lon.sum() * (squares - 1))).astype(int)
    while N.sum() < squares - 1:
        N[int(np.argmax(lon / N))] += 1
    while N.sum() > squares - 1:
        N[int(np.argmin(np.where(N > 1, lon / N, 9e9)))] -= 1
    C, A, S = [L[0][0]], [0.0], {0: 0}
    for i, (c, n) in enumerate(zip(L, N)):
        s = route.lengths(c)
        for k in range(1, n + 1):
            u = s[-1] * k / n
            p = route.point_at(c, s, u)
            q = route.point_at(c, s, max(0, u - 6))
            C.append(p)
            A.append(math.atan2(*(p - q)[::-1]))
        S[i + 1] = len(C) - 1
    return dict(centres=np.array(C), angles=np.array(A), stations=S, curve=L, lengths=lon / N)


def projection(lat, lon, ppd, W, H):
    """The projection of a W x H board centred on (lat, lon), ppd pixels per degree of latitude: a function (lat, lon) -> (x, y)."""
    E = Equirectangular(lat, lon, ppd, W / 2, H / 2)
    return lambda a, b: tuple(float(v) for v in E(a, b)[0])


def paint_board(
    output,
    stages,
    stations,
    centre,
    ppd,
    W=3200,
    H=2000,
    squares=63,
    width=74,
    names=(),
    decor=(),
    border=None,
    drawings="drawings",
    seed=4,
    look=None,
    layout=None,
):
    """Paints the board and writes <output>_vivid.png (squares in colour), _pale.png (squares still to come, pale), _rank.png (rank of each square, 16 bits) and <output>.json (centres of the squares); -> the track.

    stages     the route (see `track`); centre = (lat, lon) in the middle of the board, ppd = pixels per degree
    stations   {stop rank: (name, second name or "", drawing (rank in the sheet `drawings`, or a function (image, x, y,
               radius)) or None, (dx, dy) of the name, radius of the medallion)}
    width      width of the track; names = [(text, (lat, lon), height, colour, angle)]: names painted on the map
    decor      [(drawing, (lat, lon), height, angle)]; border = picture the painted border is cut from
    look       a `Look`: palette, font, brush, drawings (the theme); layout = what `sample_layout()` reads, for the film
    """
    look, lay = look or Look(), layout or sample_layout()
    P = projection(*centre, ppd, W, H)
    E = Equirectangular(centre[0], centre[1], ppd, W / 2, H / 2)
    T = track(stages, squares, P)
    dl = H / ppd / 2 + 0.3
    dn = W / ppd / 2 + 0.3
    coast = coastlines.rings(centre[0] - dl, centre[0] + dl, centre[1] - dn, centre[1] + dn)
    m = coastlines.land_mask([E(r[:, 1], r[:, 0]) for r in coast], W, H, around=1, limit=4)
    M = cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32) / 255
    dm = cv2.distanceTransform(255 - cv2.threshold(m, 127, 255, 0)[1], cv2.DIST_L2, 5)
    dt = cv2.distanceTransform(cv2.threshold(m, 127, 255, 0)[1], cv2.DIST_L2, 5)
    sd = cv2.GaussianBlur(dt - dm, (0, 0), 26)
    gx, gy = cv2.Sobel(sd, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(sd, cv2.CV_32F, 0, 1, ksize=5)
    ch = np.arctan2(gx, -gy)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sea = np.stack([np.interp(dm, look.sea_levels, [c[i] for c in look.sea]) for i in range(3)], -1)  # 64-bit: `shading.tint` rounds to 32
    lat = centre[0] - (yy - H / 2) / ppd
    k = np.clip((lat - lay["uplands"]["from"]) / lay["uplands"]["over"], 0, 1)[..., None]
    bottom = np.array(look.lowland, np.float32)
    top = np.array(look.upland, np.float32)
    land_colour = bottom * (1 - k) + top * k
    land_colour *= (1 - 0.10 * np.exp(-((dt / 30) ** 2)))[..., None]
    o = np.where(M[..., None] > 0.5, land_colour, sea).astype(np.uint8)
    o = look.paint(o, ch, 88, seed, 0.06)
    o = np.clip(o.astype(np.float32), 0, 255)
    k = M[..., None]
    e = coastlines.band(dt - dm, 0, 4.5)[..., None]  # the coast itself
    o = o * (1 - e * 0.85) + np.array(look.brown, np.float32) * e * 0.85
    e = (coastlines.band(dm, 26, 5) * 0.55 + coastlines.band(dm, 58, 4) * 0.3)[..., None]  # two lines of surf
    o = o * (1 - e) + np.array(look.cream, np.float32) * e
    o = o.astype(np.uint8)
    G = _Lazy(lambda: look.drawings(drawings))  # the sheet is read only if a drawing is asked for
    for i, (la, lo), h, ang in decor:
        x, y = P(la, lo)
        look.put(o, *G[i], x, y, h, ang)
    if border is not None:  # border: the painted rays of the poster, then a thin rule
        b, row = lay["border"]["width"], lay["border"]["row"]
        y0, y1, x0, x1 = lay["border"]["strip"]
        c = look.picture(border)[y0:y1, x0:x1]
        hb = cv2.resize(c, (W, int(W * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_CUBIC)
        F = o.copy()
        F[:b] = hb[row : row + b]
        F[-b:] = hb[row : row + b][::-1, ::-1]
        v = cv2.resize(cv2.rotate(hb, cv2.ROTATE_90_CLOCKWISE), (hb.shape[0], H))
        yy = np.arange(H)[:, None]
        xx = np.arange(b)[None]
        g = ((xx < yy) & (xx < H - yy))[..., None]
        F[:, :b] = np.where(g, v[:, row : row + b], F[:, :b])
        F[:, -b:] = np.where(g[:, ::-1], v[:, row : row + b][:, ::-1], F[:, -b:])  # mitred corners
        g = np.zeros((H, W), np.uint8)
        cv2.rectangle(g, (b, b), (W - b, H - b), 255, -1)
        o = np.where(g[..., None] > 0, o, F)
        cv2.rectangle(o, (b, b), (W - b, H - b), look.cream, 12, cv2.LINE_AA)
        cv2.rectangle(o, (b + 10, b + 10), (W - b - 10, H - b - 10), look.brown, 4, cv2.LINE_AA)
        cv2.rectangle(o, (b - 10, b - 10), (W - b + 10, H - b + 10), look.brown, 4, cv2.LINE_AA)
    C, A, S = T["centres"], T["angles"], T["stations"]
    st = {S[i]: v for i, v in stations.items()}
    rank = np.zeros((H, W), np.uint16)
    vivid, pale = o.copy(), o.copy()
    T5 = look.squares
    ribbon = np.zeros((H, W), np.uint8)
    for c in T["curve"]:
        cv2.polylines(ribbon, [np.int32(c * 8)], False, 255, width + 16, cv2.LINE_AA, 3)
    sh = cv2.GaussianBlur(np.roll(ribbon, (10, 7), (0, 1)), (0, 0), 9).astype(np.float32)[..., None] / 255 * 0.45
    vivid = (vivid * (1 - sh)).astype(np.uint8)
    pale = vivid.copy()
    for z in (vivid, pale):
        paste(z, np.full_like(z, look.brown), ribbon, 0, 0)
    k0 = 0
    full = np.concatenate(T["curve"])
    for i, c in enumerate(T["curve"]):  # the squares: the ribbon cut perpendicularly
        s = route.lengths(c)
        n = S[i + 1] - S[i]
        sp = s[-1] / n
        tg = np.gradient(c, axis=0)
        tg /= np.hypot(*tg.T)[:, None] + 1e-9
        no = np.c_[-tg[:, 1], tg[:, 0]]
        for k in range(1, n):
            q = S[i] + k
            j = np.where((s >= sp * (k - 0.5) + 3) & (s <= sp * (k + 0.5) - 3))[0]
            if len(j) < 2:
                continue
            po = np.int32(np.vstack([c[j] + no[j] * width / 2, (c[j] - no[j] * width / 2)[::-1]]) * 8)
            co = T5[q % 5]
            cv2.fillPoly(vivid, [po], co, cv2.LINE_AA, 3)
            cv2.fillPoly(pale, [po], tuple(int(0.30 * a + 0.70 * b) for a, b in zip(co, look.pale)), cv2.LINE_AA, 3)
            cv2.fillPoly(rank, [np.int32(po / 8)], q + 1)
            t, al = glyphs.cropped(str(q + 1), look.font, 46, look.cream if co in look.dark_squares else look.brown)
            look.put(vivid, t, al, *C[q], t.shape[0] - 4)
            t, al = glyphs.cropped(str(q + 1), look.font, 46, look.pale_ink)
            look.put(pale, t, al, *C[q], t.shape[0] - 4)
    r = np.random.default_rng(seed)  # a little texture on the squares
    gr = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.2) * 16
    vivid = np.clip(vivid + (gr * (ribbon > 0))[..., None], 0, 255).astype(np.uint8)
    pale = np.clip(pale + (gr * (ribbon > 0))[..., None], 0, 255).astype(np.uint8)
    for i, (vn, fr, de, (dx, dy), radius) in stations.items():
        q = S[i]
        x, y = [int(v) for v in C[q]]
        first = [j for j in stations if np.hypot(*(C[S[j]] - C[q])) < 5][0] == i
        for z, is_vivid in ((vivid, True), (pale, False)):
            if first:
                markers.dot(z, (x, y), radius + 4, look.red if is_vivid else look.pale_ring, radius + 9, look.brown)
                markers.dot(z, (x, y), radius - 7, look.cream)
            if first and de is not None:
                look.put(z, *G[de], x, y, radius * 1.55 * min(1, G[de][0].shape[0] / G[de][0].shape[1])) if isinstance(de, int) else de(z, x, y, radius)
            if vn:
                t, al = glyphs.cropped(vn, look.font, 82, look.night, look.cream, 9)
                look.put(z, t, al, x + dx, y + dy, t.shape[0])
        cv2.circle(rank, (x, y), radius + 9, 0, -1)
    for txt, (la, lo), h, co, ang in names:
        x, y = P(la, lo)
        t, al = glyphs.cropped(txt, look.font, h, co)
        [look.put(z, t, al, x, y, t.shape[0], ang, 0.8) for z in (vivid, pale)]
    # rank of the medallions: the square of the first visit
    for i in stations:
        q = S[i]
        first = [j for j in stations if np.hypot(*(C[S[j]] - C[q])) < 5][0] == i
        first and cv2.circle(rank, tuple(int(v) for v in C[q]), stations[i][4] + 9, q + 1, -1)
    cv2.imwrite(output + "_vivid.png", vivid)
    cv2.imwrite(output + "_pale.png", pale)
    cv2.imwrite(output + "_rank.png", (rank.astype(np.uint32) * 900).astype(np.uint16))
    json.dump(dict(W=W, H=H, centres=C.tolist(), stations={str(k): int(v) for k, v in S.items()}), open(output + ".json", "w"))
    return T


def quaternion(ax, an):
    """The rotation of angle `an` (radians) around the axis `ax`, as (w, x, y, z)."""
    ax = np.array(ax, float)
    ax /= np.linalg.norm(ax)
    return np.r_[math.cos(an / 2), ax * math.sin(an / 2)]


def quaternion_product(a, b):
    """The rotation b followed by the rotation a."""
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def play(output, board, moves, duration, step, die=None, departure=0, pawns=3, joy=0.0, fps=30, lead=0.25):
    """One game on the board `board` (the files of `paint_board`), frame by frame -> <output>.json for blender/maps/board_game.py; -> the number of frames.

    duration = length in beats, step = seconds per beat; moves = [(starting beat, arrival square, squares per jump, beats
    per jump)]; die = (beat of the throw, value, (x, y) where it lands); departure = starting square; pawns =
    number of pawns; joy = beat at which the pawns jump on the spot. The pawns follow one another one jump apart
    and bunch up at the stops. The beats fall exactly on the music: the montage starts a view `lead` seconds early.
    """
    J = json.load(open(board + ".json"))
    C = np.array(J["centres"])
    n = int(math.ceil((duration * step + 0.9) * fps))
    stat = set(J["stations"].values())
    packed = [(-34, 22), (34, 22), (0, -30), (40, -30), (-40, -30)]

    def ou(j, c):
        p = C[c] + (np.array(packed[j]) if c in stat and any(np.hypot(*(C[c] - C[s])) < 5 for s in stat) else 0)
        return p

    H = [[] for _ in range(pawns)]
    c = departure  # jumps of each pawn: (t0, t1, square a, square b)
    for t0, arrival, stride, ts in moves:
        k = 0
        while c < arrival:
            d = min(arrival, c + stride)
            for j in range(pawns):
                H[j].append((t0 + (k + j) * ts, t0 + (k + j + 1) * ts, c, d))
            c = d
            k += 1
    PI, DE, RG = [], [], []
    for f in range(n):
        t = (f / fps - lead) / step
        L = []
        rg = departure
        for j in range(pawns):
            pos, z, pe, heading, ec = ou(j, departure), 0.0, 0.0, 0.0, 1.0
            for a, b, x, y in H[j]:
                if t >= b:
                    pos = ou(j, y)
                    at = t - b
                    ec = 1 - 0.22 * math.exp(-9 * at) * math.cos(14 * at) if at < 0.8 else 1.0
                elif t > a:
                    u = (t - a) / (b - a)
                    v = smooth(u)
                    p, q = ou(j, x), ou(j, y)
                    pos = p + (q - p) * v
                    h = 0.32 + 0.0022 * np.hypot(*(q - p))
                    z = 4 * h * u * (1 - u)
                    ec = 1 + 0.16 * math.sin(math.pi * u)
                    pe = 0.0
                    heading = 0
                if j == 0 and t >= b - 0.12:
                    rg = max(rg, y)
                if t < b:
                    break
            if joy and t > joy:
                u = (t - joy + j / 3) % 1
                z = 0.75 * 4 * u * (1 - u)
                ec = 1 + 0.1 * math.sin(math.pi * u)
            L.append([float(pos[0]), float(pos[1]), z, pe, heading, ec])
        PI.append(L)
        RG.append(int(rg) + 1)
        if die is None:
            DE.append(None)
            continue
        t0, val, (dx, dy) = die
        u = (t - t0) / 3.4
        if u <= 0:
            DE.append(None)
            continue
        s = 1 - (1 - min(1, u)) ** 2.6
        Q = 9
        an = Q * math.pi / 2 * s
        side = 0.62
        x = dx + (Q * side * 200) * (1 - s) * 0.97
        y = dy - (Q * side * 200) * (1 - s) * 0.24
        z = side / 2 * (abs(math.cos(an)) + abs(math.sin(an))) + max(0, 0.9 * (1 - u * 2.2)) * abs(math.sin(u * 14))
        nz = np.array(FACE_UP[val], float)
        ax = np.cross(nz, (0, 0, 1))  # the wanted value ends up on top
        q0 = quaternion(ax, math.pi / 2) if np.linalg.norm(ax) > 0.5 else (np.array([1.0, 0, 0, 0]) if nz[2] > 0 else quaternion((1, 0, 0), math.pi))
        q = quaternion_product(quaternion((0, 0, 1), 0.30 * s + 0.1), quaternion_product(quaternion((0, 1, 0), -(an - Q * math.pi / 2)), q0))
        DE.append([float(x), float(y), float(z), *map(float, q)])
    json.dump(dict(board=board, W=J["W"], H=J["H"], n=n, pawns=PI, die=DE, rank=RG), open(output + ".json", "w"))
    return n


class BoardFrames:
    """The frames rendered by blender/maps/board_game.py in the folder `folder`, played as they are (fixed view) at `fps` frames per second."""

    fps = 30

    def __init__(s, folder):
        s.d = folder

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        n = len([f for f in os.listdir(s.d) if f.endswith(".jpg")])
        a = cv2.imread(f"{s.d}/{min(n - 1, int(t * s.fps + 0.01)):04d}.jpg")
        return sequence.fit(a, W, H, cv2.INTER_CUBIC, cv2.INTER_CUBIC)
