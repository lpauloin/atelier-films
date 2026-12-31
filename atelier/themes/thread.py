"""fil_a.py: style "The red thread": blue silks and papers (indigo, night, sky), ivory, gold fillets. A red silk thread in relief, the only red of the set, runs through the whole film.
3D scenes (blender/thread/ and blender/lanterns/ at the root of the repository), replayed by Suite:
  written      a thread writes the names on a silk cloth                 (text_strokes: skeleton of a font -> strokes)
  node      the thread, loose, tightens into a double happiness 囍     (double_happiness_loop: the whole character as one single loop)
  box      tunnel box of cut papers, the camera travels through it up to the full-frame photo
  fans  brisé fans of silk, one cutout person per blade
  lantern   đèn kéo quân: faceted paper lantern that spins, lit from inside
  lanterns   pleated paper lanterns, flat then round, rising in the night above the water
Views defined here (class names are kept in French):
  Print     full-frame photo, slow push-in, place label drawn with the thread
  Scrolls   vertical photos mounted as silk scrolls hanging from the red thread
  RopedPrints     prints hanging from the red thread; the camera sweeps from one to the next and stops on the beat
  Film       video excerpt re-edited at 30 frames per second; Canvas: the video goes on inside the woven canvas of a 3D scene
  Voice       a shot during a speech: the red thread vibrates with the voice
  Legend    a view plus a place label; Titre: chapter opening with its title; PulledBack: the view pulls back to leave room for a title
  Mirror     two stories face to face, two lines of prints moving in opposite directions; Knotted: the two threads meet and tie a knot
  Needlework    string-art piece sculpted by the thread, built by rowboat, ladybird, arche, oleron, taut_knot, teapot, piano
Also here: the place label (etiquette) and the transitions "thread" (the cord crosses the image and changes it) and "weave" (the photo weaves itself in ribbons)."""

from atelier import paths
import os, sys, math, functools

_A = paths.A
import cv2, numpy as np
from atelier import project
from atelier.core import engine
from PIL import Image, ImageDraw, ImageFont
from atelier.core.engine import D
from atelier.core.photos import photo, IDX
from atelier.grading import looks
from atelier.text import strokes
from atelier.compose import cord, paste, string_art, white_cutout
from atelier.views import hung_prints, over_a_view
from atelier.compose import spline
from atelier.themes import popup_paper
from atelier.themes.popup_paper import soft, Sequence, quad, check_faces, texture, tex_print, aspect, _turn

engine.BANDS = 0
BASK = popup_paper.BASK
RED = (28, 16, 190)
IVORY = (236, 242, 246)
NIGHT = (74, 34, 14)
GOLD = (74, 170, 222)


# ---------- writing with the thread: skeleton of a text
def skeleton(m):
    """Zhang-Suen thinning of a 0/1 mask, staircase steps removed"""
    return strokes.thin(m, staircase=True)


def text_strokes(text, font=BASK, index=0, h=360, width=5.2, short=9):
    """-> strokes [[x, y, radius]…] (centred frame, x to the right, y up), in writing order; branches continue straight ahead at crossings"""
    return strokes.font_strokes(text, font, index, h, width, short)


def double_happiness_loop(w=0.080, cut=0.030):
    """the character 囍 as one single loop: outline of the strokes widened by w, each hole linked to the outside by a cut -> [[x, y]…] centred, about 3.7 high"""
    from shapely.geometry import LineString
    from shapely.ops import unary_union, nearest_points

    L = [[(-1.72, 3.55), (1.72, 3.55)], [(-2.0, 1.72), (2.0, 1.72)]]
    for c in (-0.93, 0.93):
        L += [
            [(c, 3.95), (c, 2.74)],
            [(c - 0.55, 3.12), (c + 0.55, 3.12)],
            [(c - 0.55, 2.74), (c + 0.55, 2.74), (c + 0.55, 2.18), (c - 0.55, 2.18), (c - 0.55, 2.74)],
            [(c - 0.30, 2.18), (c - 0.30, 1.72)],
            [(c + 0.30, 2.18), (c + 0.30, 1.72)],
            [(c - 0.62, 1.28), (c + 0.62, 1.28), (c + 0.62, 0.52), (c - 0.62, 0.52), (c - 0.62, 1.28)],
            [(c, 1.72), (c, 1.28)],
        ]
    G = unary_union([LineString(l).buffer(w, join_style=1, quad_segs=8) for l in L])
    while len(G.interiors):
        ext = LineString(G.exterior.coords)
        h = min(G.interiors, key=lambda q: q.distance(ext))
        a, b = nearest_points(LineString(h.coords), ext)
        v = np.subtract(b.coords[0], a.coords[0])
        v /= np.linalg.norm(v)
        G = G.difference(LineString([np.array(a.coords[0]) - v * 0.03, np.array(b.coords[0]) + v * 0.03]).buffer(cut / 2, cap_style=2))
        G = G if G.geom_type == "Polygon" else max(G.geoms, key=lambda g: g.area)
    P = np.array(G.exterior.coords)[:-1]
    n = 6000
    Q = np.r_[P, P[:1]]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s = np.linspace(0, l[-1], n, endpoint=False)
    P = np.stack([np.interp(s, l, Q[:, k]) for k in (0, 1)], 1)
    g = np.exp(-0.5 * (np.arange(-24, 25) / 4.5) ** 2)
    g /= g.sum()
    P = np.stack([np.convolve(np.r_[P[-24:, k], P[:, k], P[:24, k]], g, "valid") for k in (0, 1)], 1)
    return np.roll(P, -int(np.argmin(np.hypot(P[:, 0], P[:, 1] - 3.7))), 0) - [0, 2.23]


# ---------- sets: all the red of the visuals turns blue, the gold stays
in_blue = looks.reds_to_hue  # a: BGR; reds become indigo, golds and whites do not move


clear_white = white_cutout.flooded  # white background -> transparent (BGRA)


# ---------- the thread in two dimensions (same three-strand cord as in 3D)
THREAD = (34, 22, 226)  # the red of the silk thread


def draw_cord(o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
    """draws the cord along x = xc[y] (or y = xc[x] if vertical=False), radius r in pixels, between y0 and y1"""
    return cord.draw(o, xc, r, y0, y1, shadow, vertical, THREAD)


from atelier.wipes import blinds, crossing


def thread(A, B, e, direction=1):
    """the red thread crosses the image, undulating; behind it, the other photo"""
    return crossing.cord_pass(A, B, e, draw_cord, direction)


weave = blinds.weave  # the new photo weaves itself: silk ribbons that pass over, under, then pull taut into a smooth image


engine.EXTRA.update(thread=thread, thread_left=lambda A, B, e: thread(A, B, e, -1), weave=weave)


# ---------- place label: night-blue silk ribbon, ivory text, underlined by the thread
@functools.lru_cache(40)
def _ribbon(vn, fr, h):
    f1, f2 = ImageFont.truetype(BASK, round(h * 0.46), index=4), ImageFont.truetype(BASK, round(h * 0.27), index=2)
    w = int(max(f1.getlength(vn), f2.getlength(fr)) + h * 1.05)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((h * 0.50, h * 0.47), vn, font=f1, fill=(246, 242, 232, 255), anchor="ls")
    d.text((h * 0.50, h * 0.92), fr, font=f2, fill=(232, 200, 130, 255), anchor="ls")
    a = np.asarray(im)
    return a[..., [2, 1, 0, 3]].astype(np.float32)


def place_label(o, place, t, corner="bg", d=9.0, size=0.125):
    """lieu = (Vietnamese, French and date). The thread enters from the edge, pulls the ribbon, then everything withdraws before the end (d)"""
    H, W = o.shape[:2]
    h = round(size * H)
    a = _ribbon(*place, h)
    w = a.shape[1]
    e = soft(t / 0.9) * soft((d - t) / 0.5)
    g = corner[1] == "g"
    if e <= 0.01:
        return o
    y = int(0.085 * H) if corner[0] == "h" else int(H - h - 0.115 * H)
    L = int((w + 0.035 * W) * e)
    mg = int(0.12 * h)
    x1 = L if g else W
    x0 = 0 if g else W - L
    z = o[y - mg : y + h + 2 * mg, x0:x1].astype(np.float32)
    r = np.ones(z.shape[:2], np.float32)
    f = int(0.55 * h)
    u = np.clip(np.arange(L) / f, 0, 1)
    r *= (u[::-1] if g else u)[None] ** 0.7
    n = np.float32(NIGHT)
    z = z * (1 - 0.84 * r[..., None]) + n * 0.84 * r[..., None]
    dx = L - w if g else 0
    tx = z[mg : mg + h]
    c0 = max(0, dx)
    a0 = max(0, -dx)
    n_ = min(L - c0, w - a0)
    te = soft((t - 0.35) / 0.7) * soft((d - t) / 0.35)
    q = a[:, a0 : a0 + n_]
    k = q[..., 3:] / 255 * te
    tx[:, c0 : c0 + n_] = tx[:, c0 : c0 + n_] * (1 - k) + q[..., :3] * k
    o = o.copy()
    o[y - mg : y + h + 2 * mg, x0:x1] = np.clip(z, 0, 255).astype(np.uint8)
    X = np.arange(W, dtype=np.float32)
    yc = y + h + 1.15 * mg + 0.010 * H * np.sin(X / W * 16 + 1.2 * t) * np.clip(np.abs(X - (0 if g else W)) / (0.2 * W), 0.15, 1)
    return draw_cord(o, yc, 0.0042 * W, 0 if g else W - L - 0.02 * W, L + 0.02 * W if g else W, 0.35, False)


# ---------- views
class Print(popup_paper.Print):
    """full-frame photo, slow push-in; place label drawn with the thread"""

    def label(s, o, t, d):
        return place_label(o, s.place, max(0.0, t - 0.25) - 0.35, s.corner, d - 0.5 - 0.5)


_background = hung_prints.soft_backdrop  # _background(W, H, f): the silk picture f darkened, blurred and vignetted, a quarter larger than the frame


class _Thread:
    """what this look gives to the shared views: its cord"""

    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        return draw_cord(o, xc, r, y0, y1, shadow, vertical)


def _scroll(n, h):
    """mounted scroll: whole photo, gold fillet, sky-blue silk, night-blue bands at top and bottom"""
    return hung_prints.scroll_mount(n, h, band=NIGHT, fillet=GOLD)


class Scrolls(_Thread, hung_prints.HangingScrolls):
    """vertical photos mounted as silk scrolls hanging from the red thread; each one unrolls in turn in front of an indigo silk"""

    gold = property(lambda s: GOLD)

    def mount(s, n, h):
        return _scroll(n, h)


_small_print = hung_prints.small_print  # _small_print(n, h): whole photo as a small print with an ivory margin, on a transparent background: [h, w, 4]


class RopedPrints(_Thread, hung_prints.RopeLine):
    """the rope line: the prints hang from the red thread in front of the silk; the camera sweeps from one to the next, stops on the beat, the prints swing by inertia.
    ns = names, stops = duration of each stop in seconds (sweep included), direction = 1 to the right, -1 to the left"""

    def print_of(s, n, h):
        return _small_print(n, h)


# ---------- the thread that sculpts: the string-art pieces (axes: x to the right, y towards the back, z up; fits comfortably in 2.7 × 1.5 × 1)
_resample = spline.resample  # n points evenly spaced along a polyline


def smooth_line(P, n=80):
    """smooth curve through points (Catmull-Rom), n points evenly spaced"""
    return spline.resample(spline.catmull_rom(P, 24, "reflect", "late"), n)


DENS = 1.55  # fineness of the sheets: more threads, thinner ones


class Needlework(string_art.StringArt):
    """accumulates the sheets of blue threads and the edges of the red thread; .scene(...) returns the scenario"""

    density = property(lambda s: DENS)


circle = string_art.circle


corners = string_art.corners  # corners(o, L, H, n, y, ton, when): the four corners of the frame as parabolas of threads (envelopes of straight lines)


def rowboat():
    """Mekong sampan: hull in two sheets, roof of mats on hoops, oar, water"""
    o = Needlework()
    u = np.linspace(-1, 1, 90)
    X = 1.30 * u
    zb = -0.30 + 0.44 * np.abs(u) ** 2.6
    w = 0.40 * (1 - np.abs(u) ** 2.4) ** 0.8
    zk = -0.66 + 0.62 * np.abs(u) ** 3.2
    G, D, Q = np.c_[X, -w, zb], np.c_[X, w, zb], np.c_[X * 0.97, 0 * X, zk]
    o.sheet(D, Q, 58, 4, (0, 5, 1), (0.12, 0.42))
    o.sheet(G, Q, 70, 4, (1, 2, 1), (0.18, 0.55))
    o.sheet(G, Q, 70, -4, (0, 1, 0), (0.24, 0.60))
    arc = lambda x, k=1.0: np.stack(
        [np.full(40, x), -0.36 * k * np.cos(np.linspace(0, np.pi, 40)), -0.26 + 0.62 * k * np.sin(np.linspace(0, np.pi, 40)) ** 0.85], 1
    )
    xs = [-0.50, -0.18, 0.16, 0.50]
    for a, b in zip(xs, xs[1:]):
        o.sheet(arc(a), arc(b), 26, 5, (2, 3, 2), (0.50, 0.82), True)
    for i, y in enumerate(np.linspace(-0.75, 0.75, 7)):
        x = np.linspace(-1.5, 1.5, 60)
        L = np.c_[x, np.full(60, y), -0.66 + 0.035 * np.sin(5 * x + i * 1.3)]
        o.sheet(L[:30], L[30:], 9, 0, (1, 2, 0), (0.60, 0.95))
    oar = np.array([(0.74, -0.12, 0.20), (1.02, -0.34, -0.16), (1.42, -0.66, -0.72)])
    o.red(
        smooth_line(np.r_[G[::9]], 120),
        D[::-1][::3],
        arc(xs[0]),
        arc(xs[1])[::-1],
        arc(xs[2]),
        arc(xs[3])[::-1],
        smooth_line([(0.50, -0.36, -0.26), (0.60, -0.30, 0.02), oar[0]], 30),
        oar,
    )
    return o


def ladybird():
    """convertible Beetle, front to the left: body as sheets between two profiles, fenders, wheels as chords"""
    o = Needlework()
    P = np.array([(-1.27, -0.20), (-1.25, -0.04), (-1.12, 0.10), (-0.88, 0.20), (-0.60, 0.255), (-0.34, 0.275)])
    A = np.array([(0.46, 0.285), (0.66, 0.305), (0.86, 0.27), (1.04, 0.17), (1.18, 0.01), (1.25, -0.20)])
    L3 = lambda Q, y: np.c_[Q[:, 0], np.full(len(Q), y), Q[:, 1]]
    hood = lambda y, k=1.0: smooth_line(L3(P, y) * [1, 1, 1], 60)
    soft_top = lambda y: smooth_line(L3(A, y), 60)
    W = 0.44
    o.sheet(hood(-W), hood(W), 40, 3, (1, 2, 1), (0.10, 0.34), True)
    o.sheet(soft_top(-W), soft_top(W), 34, 3, (2, 3, 2), (0.22, 0.48), True)
    bottom = lambda y: np.array([(-0.42, y, -0.36), (0.42, y, -0.36)])
    top = lambda y: np.array([(-0.36, y, 0.275), (0.46, y, 0.285)])
    for y, q in ((W, (0.30, 0.50)), (-W - 0.01, (0.40, 0.66))):
        o.sheet(top(y), bottom(y), 40, 5, (0, 1, 0), q, True)
    pb = lambda x, y0, y1: np.array(
        [(x, y0, 0.29), (x + 0.17, y0 + 0.04 * np.sign(y1 - y0), 0.66), (x + 0.17, y1 - 0.04 * np.sign(y1 - y0), 0.66), (x, y1, 0.29)]
    )
    showcase = pb(-0.36, -W + 0.02, W - 0.02)
    o.sheet(np.array([showcase[0], showcase[3]]), np.array([showcase[1], showcase[2]]), 22, 0, (3, 2), (0.50, 0.62))
    ca = lambda y: np.c_[0.56 + 0.15 * np.cos(np.linspace(0, 2 * np.pi, 40)), np.full(40, y), 0.37 + 0.085 * np.sin(np.linspace(0, 2 * np.pi, 40))]
    o.sheet(ca(-W + 0.03), ca(W - 0.03), 26, 3, (5, 0, 1), (0.55, 0.72), True, True)
    for cx in (-0.74, 0.74):
        for y, q in ((W + 0.10, (0.45, 0.62)), (-W - 0.12, (0.58, 0.92))):
            o.chords(circle((cx, y, -0.40), 0.245, 60), 30, 11, (3, 2, 3), q, "roue%d" % (cx > 0))
            o.chords(circle((cx, y, -0.40), 0.115, 60), 12, 5, (4, 4), q, "roue%d" % (cx > 0))
            an = np.linspace(math.radians(200), math.radians(-18), 50)
            wing = lambda r, yy: np.c_[cx + r * np.cos(an), np.full(50, yy), -0.40 + r * 1.02 * np.sin(an)]
            s_ = np.sign(y)
            o.sheet(wing(0.30, y), wing(0.40, y - 0.16 * s_), 34, 4, (1, 0, 2), q, True)
    o.chords(circle((-1.13, -W + 0.02, -0.06), 0.075, 40), 14, 6, (3, 4), (0.80, 0.95))
    an = np.linspace(math.radians(200), math.radians(-18), 50)
    wing_edge = lambda cx: np.c_[cx + 0.31 * np.cos(an), np.full(50, -W - 0.13), -0.40 + 0.315 * np.sin(an)]
    y = -W - 0.02
    o.red(
        L3(np.array([(-1.30, -0.30), (-1.30, -0.18)]), y),
        hood(y),
        showcase[[0, 1, 2, 3, 2, 1, 0]],
        np.array([(-0.36, y, 0.275), (0.46, y, 0.285)]),
        soft_top(y),
        L3(np.array([(1.29, -0.18), (1.29, -0.30), (1.05, -0.42)]), y),
        wing_edge(0.74)[::-1],
        np.array([(0.42, y, -0.37), (-0.42, y, -0.37)]),
        wing_edge(-0.74)[::-1],
        circle((-0.74, -W - 0.125, -0.40), 0.255, 50, a0=math.pi),
        np.array([(-0.42, y, -0.37), (0.42, y, -0.37)]),
        circle((0.74, -W - 0.125, -0.40), 0.255, 50, a0=math.pi),
    )
    return o


def arch():
    """balloon arch: lace tube and balloons as balls of chords"""
    o = Needlework()
    g = np.random.default_rng(6)
    C = lambda a: np.stack([1.12 * np.cos(a), 0 * a, -0.80 + 1.50 * np.sin(a)], -1)
    n = 150
    for k in range(2):
        for i in range(n):
            a0, a1 = np.pi * (1 - i / n), np.pi * (1 - min(1, (i + 9) / n))
            p, q = C(np.array([a0]))[0], C(np.array([a1]))[0]
            ph = i * 2.4 + k * np.pi
            pt = lambda c, f: c + 0.13 * np.array([c[0] / 1.15 * math.cos(f), math.sin(f), (c[2] + 0.8) / 1.5 * math.cos(f)])
            o.f.append([*pt(p, ph), *pt(q, ph + 2.3), (0, 1, 5)[i % 3]])
            o.t.append(0.05 + 0.55 * i / n)
    m = 21
    for j in range(m):
        a = np.pi * (1 - (j + 0.5) / m)
        r = (0.17, 0.125, 0.15)[j % 3]
        c = C(np.array([a]))[0] + np.array([0, (-0.16, 0.10, -0.08)[j % 3], 0]) + np.array([math.cos(a), 0, math.sin(a)]) * (0.05, -0.05, 0.02)[j % 3]
        k = 30 if j % 3 == 0 else 22
        i = np.arange(k) + 0.5
        th = np.arccos(1 - 2 * i / k)
        fi = np.pi * (1 + 5**0.5) * i
        S_ = c + r * np.stack([np.cos(fi) * np.sin(th), np.sin(fi) * np.sin(th), np.cos(th)], 1)
        for q in range(k):
            for z in (5, 8):
                o.f.append([*S_[q], *S_[(q + z) % k], (3, 2, 1)[j % 3]])
                o.t.append(0.25 + 0.65 * j / m + 0.05 * g.random())
    a = np.linspace(np.pi, 0, 500)
    w = C(a)
    o.red(w + 0.20 * np.stack([np.cos(a) * np.cos(26 * a), np.sin(26 * a), np.sin(a) * np.cos(26 * a)], 1))
    q = np.linspace(0, 2 * np.pi, 120)
    h = 0.024 * np.stack([16 * np.sin(q) ** 3, 0 * q, 13 * np.cos(q) - 5 * np.cos(2 * q) - 2 * np.cos(3 * q) - np.cos(4 * q)], 1) + [0, 0, -0.12]
    o.red(np.array([(0.6, -0.05, -0.6), (0.1, -0.02, -0.52)]), np.roll(h[:-1], 60, 0), h[60:61])
    return o


def oleron():
    """the lighthouse and its beams, the windmill and its turning sails, the sea"""
    o = Needlework()
    cx = 0.62
    an = lambda r, z, c=cx, y=0.0: (
        np.array([c, y, z]) + np.stack([r * np.cos(np.linspace(0, 2 * np.pi, 60)), r * np.sin(np.linspace(0, 2 * np.pi, 60)), 0 * np.linspace(0, 1, 60)], 1)
    )
    for a, b, q, tn in ((-0.72, -0.30, (0.05, 0.25), (3, 2)), (-0.30, 0.10, (0.15, 0.35), (0, 1)), (0.10, 0.44, (0.25, 0.45), (3, 2))):
        r = lambda z: 0.27 - 0.10 * (z + 0.72) / 1.16
        o.sheet(an(r(a), a), an(r(b), b), 40, 6, tn, q, True, True)
    o.sheet(an(0.23, 0.46), an(0.13, 0.52), 26, 3, (1, 2), (0.42, 0.5), False, True)
    o.sheet(an(0.12, 0.52), an(0.12, 0.68), 20, 4, (4, 3), (0.45, 0.55), True, True)
    o.sheet(an(0.15, 0.68), np.repeat([[cx, 0, 0.84]], 60, 0) + 1e-3 * an(1, 0, 0), 24, 0, (0, 1), (0.5, 0.6), False, True)
    for sx in (-1, 1):
        L = [(cx, 0, 0.56), (cx, 0, 0.64)]
        M = [(1.58 * sx, -0.55, 0.30 if sx < 0 else 0.40), (1.58 * sx, -0.2, 0.88)]
        o.sheet(L, M, 26, 0, (4, 3), (0.80, 1.0))
    c2 = -0.68
    o.sheet(an(0.34, -0.72, c2), an(0.24, 0.06, c2), 44, 7, (1, 2, 0), (0.20, 0.50), True, True)
    o.sheet(an(0.26, 0.06, c2), np.repeat([[c2, 0, 0.36]], 60, 0) + 1e-3 * an(1, 0, 0), 30, 0, (0, 5), (0.42, 0.55), False, True)
    O = np.array([c2, -0.32, 0.12])
    red = []
    for k in range(4):
        a = k * np.pi / 2 + 0.5
        d, p = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
        A, B = O + d * 0.12, O + d * 0.66
        o.sheet([A, B], [A + p * 0.17, B + p * 0.17], 15, 0, (3, 2), (0.55, 0.78), group="wings")
        o.sheet([A, A + p * 0.17], [B, B + p * 0.17], 5, 0, (2, 3), (0.6, 0.8), group="wings")
        red += [O, B, B + p * 0.17, A + p * 0.17, A]
    for i, y in enumerate(np.linspace(-0.85, 0.85, 8)):
        x = np.linspace(-1.55, 1.55, 80)
        L = np.c_[x, np.full(80, y), -0.74 + 0.045 * np.sin(4.2 * x + i * 1.1)]
        o.sheet(L[:40], L[40:], 9, 0, (1, 2, 0), (0.62, 0.95))
    t = np.linspace(0, 1, 400)
    hel = np.stack([cx + (0.275 - 0.10 * t) * np.cos(2 * np.pi * 5 * t + 2), (0.275 - 0.10 * t) * np.sin(2 * np.pi * 5 * t + 2), -0.72 + 1.16 * t], 1)
    o.red(
        np.array(red + [O]),
        np.array([(c2 + 0.24, -0.05, 0.06), (c2 + 0.34, -0.05, -0.70)]),
        smooth_line([(c2 + 0.34, -0.05, -0.70), (-0.1, -0.3, -0.66), (0.2, -0.2, -0.74), hel[0]], 60),
        hel,
        circle((cx, 0, 0.46), 0.235, 60, "z"),
        np.array([(cx + 0.13, 0, 0.52), (cx + 0.15, 0, 0.68), (cx, 0, 0.86)]),
    )
    o.n_wings = 21
    return o


def taut_knot(loop, k=0.40):
    """the double happiness hanging in the middle of a rosette of chords"""
    o = Needlework()
    el = lambda a, b, y: np.stack([a * np.cos(np.linspace(0, 2 * np.pi, 200)), np.full(200, y), b * np.sin(np.linspace(0, 2 * np.pi, 200))], 1)
    o.chords(el(1.52, 0.86, 0.16), 150, 57, (0, 1, 5), (0.0, 0.5))
    o.chords(el(1.52, 0.86, 0.10), 120, 40, (5, 0, 0), (0.1, 0.6))
    B = np.asarray(loop) * k
    o.red(np.c_[B[:, 0], np.full(len(B), -0.10), B[:, 1]])
    return o


def teapot():
    """wedding teapot and its two cups: belly in crossed sheets, spout and handle in rings, double happiness in red thread on the belly"""
    o = Needlework()
    A = lambda r, z, x=-0.02, y=0.0: circle((x, y, z), r, 80, "z")
    P = [(0.34, -0.62), (0.32, -0.56), (0.55, -0.38), (0.655, -0.10), (0.60, 0.14), (0.44, 0.32), (0.31, 0.38)]
    for i in range(1, len(P) - 1):
        q = 0.05 + 0.09 * i
        o.sheet(A(*P[i]), A(*P[i + 1]), 56, 5, ((0, 1), (1, 0), (2, 1), (1, 0), (3, 2))[i - 1], (q, q + 0.16), True, True)
    o.sheet(A(*P[0]), A(*P[1]), 50, 2, (4,), (0.04, 0.14), False, True)
    o.sheet(A(0.31, 0.39), A(0.07, 0.53), 44, 6, (3, 2), (0.55, 0.68), True, True)
    o.sheet(A(0.05, 0.53), A(0.085, 0.60), 18, 3, (4,), (0.66, 0.72), True, True)
    o.sheet(A(0.085, 0.60), A(0.012, 0.67), 18, 2, (4,), (0.70, 0.76), True, True)

    def tube(C, R, n, q, tone, k):
        C = smooth_line(C, k)
        T = np.gradient(C, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        Y = np.array([0, 1.0, 0])
        N = np.cross(T, Y)
        a = np.linspace(0, 2 * np.pi, 48)
        R = np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(R)), R)
        G = [c + r * (np.cos(a)[:, None] * Y + np.sin(a)[:, None] * m) for c, r, m in zip(C, R, N)]
        for i in range(k - 1):
            u = q[0] + (q[1] - q[0]) * i / k
            o.sheet(G[i], G[i + 1], n, 2, tone, (u, u + 0.08), True, True)
        return C, G

    spout, gb = tube([(0.50, 0, -0.22), (0.74, 0, -0.10), (0.88, 0, 0.14), (1.06, 0, 0.36)], (0.17, 0.12, 0.075, 0.062), 20, (0.45, 0.68), (0, 1, 2), 7)
    an_, ga = tube(
        [(-0.50, 0, 0.22), (-0.82, 0, 0.30), (-1.02, 0, 0.08), (-0.94, 0, -0.20), (-0.60, 0, -0.30)],
        (0.05, 0.055, 0.055, 0.05, 0.045),
        12,
        (0.55, 0.80),
        (1, 2),
        12,
    )
    for sx, q in ((-0.62, 0.72), (0.66, 0.78)):
        o.sheet(A(0.09, -0.62, sx, -0.74), A(0.17, -0.42, sx, -0.74), 26, 4, (3, 2), (q, q + 0.16), True, True)
    r = lambda z: np.interp(z, [b for _, b in P], [a for a, _ in P])
    B = double_happiness_loop()
    B = B[:, [0, -1]] if B.shape[1] > 2 else B
    B = B - (B.max(0) + B.min(0)) / 2
    B = B * 0.56 / np.ptp(B[:, 1])
    z = B[:, 1] - 0.08
    x = B[:, 0]
    L = np.c_[x - 0.02, -np.sqrt(np.maximum(r(z) ** 2 - x**2, 0.01)) - 0.035, z]
    o.red(circle((-0.02, 0, -0.56), 0.335, 60, "z"), L, A(0.32, 0.385), gb[-1])
    return o


def piano():
    """grand piano: case as a crossed sheet, strings of gold and ivory, keyboard, raised lid, three legs"""
    o = Needlework()
    C = smooth_line(
        [
            (-0.85, -0.62, 0),
            (-0.85, 0, 0),
            (-0.84, 0.55, 0),
            (-0.68, 0.86, 0),
            (-0.38, 0.90, 0),
            (-0.10, 0.70, 0),
            (0.12, 0.34, 0),
            (0.42, 0.14, 0),
            (0.74, 0.04, 0),
            (0.85, -0.20, 0),
            (0.85, -0.62, 0),
        ],
        160,
    )
    Z = lambda P, z: P * [1, 1, 0] + [0, 0, z]
    outline_ = np.r_[C, [(0, -0.62, 0)], C[:1]]
    o.sheet(Z(C, 0.12), Z(C, -0.16), 96, 3, (0, 1, 0), (0.02, 0.30), True)
    o.sheet([(-0.85, -0.62, -0.10), (0.85, -0.62, -0.10)], [(-0.85, -0.62, -0.16), (0.85, -0.62, -0.16)], 50, 0, (0, 1), (0.28, 0.36))
    xs = np.linspace(-0.80, 0.80, 60)
    border = np.array([C[(np.abs(C[:, 0] - x) + (C[:, 1] < -0.1) * 9).argmin(), 1] for x in xs])
    o.sheet(
        np.c_[xs, np.full(60, -0.26), np.full(60, 0.07)],
        np.c_[xs, np.maximum(border - 0.04, -0.2), np.full(60, 0.07)],
        46,
        0,
        (4, 3, 4),
        (0.34, 0.56),
        group="cordes",
    )
    o.sheet([(-0.79, -0.62, -0.03), (0.79, -0.62, -0.03)], [(-0.79, -0.38, -0.03), (0.79, -0.38, -0.03)], 68, 0, (3,), (0.40, 0.62))
    n = [k for k in range(42) if k % 7 not in (2, 6)]
    for i, k in enumerate(n):
        x = -0.77 + 1.54 * k / 41
        [(o.f.append([x + e, -0.53, 0.012, x + e, -0.38, 0.012, 5]), o.t.append(0.55 + 0.15 * i / len(n))) for e in (-0.006, 0, 0.006)]
    a = math.radians(42)
    u = C[:, 0] + 0.85
    L = np.c_[-0.85 + u * math.cos(a), C[:, 1], 0.13 + u * math.sin(a)]
    k = C[:, 1] > -0.24
    G = L[k & (u > 0.03)]
    H_ = G * [0, 1, 0] + [-0.85, 0, 0.13]
    o.sheet(H_, G, 74, 0, (1, 2, 1), (0.55, 0.85))
    o.sheet(np.array([(-0.60, -0.30, 0.13), (0.60, -0.30, 0.13)]), np.array([(-0.52, -0.22, 0.40), (0.52, -0.22, 0.40)]), 30, 3, (2, 3), (0.70, 0.85), True)
    for x, y in ((-0.72, -0.45), (0.72, -0.45), (-0.42, 0.66)):
        o.sheet(circle((x, y, -0.17), 0.075, 40, "z"), circle((x, y, -0.95), 0.045, 40, "z"), 16, 4, (0, 1), (0.75, 0.95), True, True)
        o.chords(circle((x, y, -0.95), 0.07, 30, "z"), 10, 4, (4,), (0.9, 0.98))
    bl = np.array([(0.85, -0.62, 0.12), (0.85, -0.62, -0.16), (-0.85, -0.62, -0.16), (-0.85, -0.62, 0.12)])
    o.red(
        Z(C, 0.125),
        bl,
        np.array([(-0.85, -0.24, 0.13)]),
        G if np.hypot(*(G[0] - [-0.85, -0.24, 0.13])[:2]) < np.hypot(*(G[-1] - [-0.85, -0.24, 0.13])[:2]) else G[::-1],
        np.array([(0.70, 0.04, 0.13)]),
    )
    return o


# ---------- video excerpts
import subprocess
from atelier.views import clip_view, speech

# names from before the translation, for montages that star-import this module


class Film(clip_view.CroppedClip):
    """re-edited excerpt: f = file from originals/, a = start (s), duration = useful duration; cadre = (x, y, w, h) as a fraction of the upright image, hlg = conversion from HLG to bt709.
    Frames are extracted at 30 fps (25 -> 30 by motion compensation: no duplicated frame); margin of .25 s before and after if "edges" (edges)"""

    def label(s, o, u, d):
        return place_label(o, s.place, u - 0.35, s.corner, d - 1.0)


class Canvas(clip_view.InsetClip):
    """the video goes on inside the woven canvas, camera stopped: last 3D frame of the scene, excerpt laid exactly on the canvas (marge = the margin of the scene)"""


def _voice(f, a, n):
    """strength of the voice (0 to 1), 100 measurements per second"""
    return speech.voice_envelope(f"{D}/originals/{f}", a, n)


class Voice(speech.VoiceLine):
    """a shot during which a speech is heard: the red thread, stretched across the bottom of the image, vibrates with the voice. ta = second of the source at the start of the shot, seg = (start, duration) of the whole speech"""

    def draw(s, o, y, x0, x1):
        return draw_cord(o, y, 0.0050 * o.shape[1], x0, x1, 0.45, False)


class Legend(over_a_view.Labelled):
    """a view, and a label drawn with the thread from t0 on"""

    def label(s, o, t):
        return place_label(o, s.place, t, s.corner, 99.0)


@functools.lru_cache(8)
def _title(vi, fr, H):
    """chapter title: Vietnamese in large type, French and date below; [h, w, 4]"""
    f1, f2 = ImageFont.truetype(BASK, round(H * 0.118), index=4), ImageFont.truetype(BASK, round(H * 0.050), index=2)
    w = int(max(f1.getlength(vi), f2.getlength(fr)) + 0.1 * H)
    h = int(0.225 * H)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((w / 2, 0.118 * H), vi, font=f1, fill=(248, 244, 234, 255), anchor="ms")
    d.text((w / 2, 0.200 * H), fr, font=f2, fill=(238, 206, 136, 255), anchor="ms")
    return np.asarray(im)[..., [2, 1, 0, 3]].astype(np.float32)


class Title(_Thread, over_a_view.TitledBelow):
    """chapter opening: the view (the string-art piece), and the title at the bottom between t0 and t1; the red thread underlines it"""

    shade = property(lambda s: NIGHT)

    def plate(s, vi, fr, H):
        return _title(vi, fr, H)


class PulledBack(over_a_view.PulledBack):
    """the view slowly pulls back (scale 1 to k, top edge fixed) from t0 on, to leave room for a title; plain background only"""


# ---------- two stories mirrored: two vertical threads, two lines of prints moving in opposite directions, face to face at each stop
_half_print = (
    hung_prints.half_print
)  # _half_print(n, W, H, cy): photo cropped as little as possible to fit between 3:4 and 7:5, ivory margin, within half the width


@functools.lru_cache(8)
def _date(txt, H):
    f = ImageFont.truetype(BASK, round(H * 0.052), index=4)
    w = int(f.getlength(txt) + 0.07 * H)
    im = Image.new("RGBA", (w, int(0.080 * H)), (14, 34, 74, 225))
    ImageDraw.Draw(im).text((w / 2, 0.058 * H), txt, font=f, fill=(246, 242, 232, 255), anchor="ms")
    return np.asarray(im)[..., [2, 1, 0, 3]].astype(np.float32)


class Mirror(_Thread, hung_prints.FacingColumns):
    """pairs = [(her, him, her cy, his cy)]; the left line goes up, the right one goes down, and each pair stops face to face. stops in seconds, dates = (left, right)"""

    def print_of(s, n, W, H, cy):
        return _half_print(n, W, H, cy)

    def date_plate(s, text, H):
        return _date(text, H)


class Knotted(hung_prints.KnotReveal):
    """the two lines leave, the two threads come together, tie a knot, then part to reveal the shared photo"""
