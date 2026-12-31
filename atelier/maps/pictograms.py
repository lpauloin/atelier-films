"""Pictograms of a hand-painted map, in the manner of the old painted itineraries: relief, rivers, buildings, trees, animals, a compass rose.

Each function draws one pictogram in the image `o` (BGR, drawn in place), at a point given in pixels, with a size in
pixels: a map computed for a frame of another size keeps the same drawing. `ep` is the width of the ink line, `g` the
seed of what is drawn by chance (the bumps of a range, the waves of a river). The colours are those of a miniature
(muted earths, cobalt, tomato red, gold, sepia ink); most pictograms take their main colour as an argument.

    relief      hill, hills (a range of humps), volcano, castle_rock (a rock pierced with windows), chimney (a rock chimney
                with its cap)
    water       river (ribbon with inked banks and small waves)
    buildings   house, dome, minaret, red_church, caravanserai, dovecote (a rock face with painted niches),
                underground_city (a cross-section of galleries), tent
    life        tree (cypress, poplar or round), sheep, jar, balloon (a hot-air balloon)
    the trip    dashed_route (short dashes along a smooth curve), compass_rose

They are built from `compose.subpixel` (shapes to a sixteenth of a pixel) and `compose.spline` (Catmull-Rom curves).
Used by the painted map of the illuminated theme (`maps/painted_map.py` shows such a map on screen).
"""

import math

import cv2
import numpy as np

from atelier.compose import spline
from atelier.compose.subpixel import blade, disc, ellipse, fill, placed, quadratic, stroke
from atelier.grading.palette import bgr, shade

COBALT, TOMATO, ENAMEL = bgr("#1f3d8c"), bgr("#bf4630"), bgr("#f3efe3")
GOLD, DARK_GOLD, OCHRE = bgr("#c39a3c"), bgr("#8a6420"), bgr("#c88f3e")


def _curve(pts, n=8, closed=True):
    """Catmull-Rom curve through the points, n samples per span"""
    return spline.catmull_rom(pts, n, "closed" if closed else "clamp")


SEPIA = bgr("#5b4130")
EARTHS = [bgr("#dcb7a4"), bgr("#bfa9bb"), bgr("#dcc48f"), bgr("#adb98f"), bgr("#aebac2"), bgr("#e4d4ae"), bgr("#d3a488")]


def hill(o, x, y, w, h, colour, g=0, ep=1.0):
    """a rock hump as in the miniatures: rounded tongue, light highlight at the top left, sepia outline"""
    r = np.random.default_rng(g)
    j = lambda a: (r.random() - 0.5) * a
    c = _curve(
        [
            (x - w / 2, y),
            (x - w * (0.44 + j(0.06)), y - h * 0.50),
            (x - w * (0.16 + j(0.1)), y - h * (0.95 + j(0.1))),
            (x + w * (0.14 + j(0.1)), y - h * (0.90 + j(0.12))),
            (x + w * (0.42 + j(0.06)), y - h * 0.48),
            (x + w / 2, y),
        ],
        8,
        False,
    )
    fill(o, c, colour)
    c2 = (c - (x, y)) * (0.62, 0.66) + (x - w * 0.10, y - h * 0.22)
    fill(o, c2, shade(colour, 0.30))
    stroke(o, c, shade(colour, -0.42), ep)


def hills(o, x, y, w, h, n, g=0, tints=None, ep=1.0):
    """a cluster of humps, those at the back first"""
    r = np.random.default_rng(g)
    T = tints or EARTHS
    L = sorted([(r.uniform(-0.5, 0.5), r.uniform(0, 1), r.uniform(0.6, 1.0), int(r.integers(0, len(T)))) for _ in range(n)], key=lambda a: a[1])
    for i, (dx, dy, k, t) in enumerate(L):
        hill(o, x + dx * w, y - (1 - dy) * h * 0.55, w * 0.34 * k, h * 0.62 * k, T[t], g * 31 + i, ep)


def volcano(o, x, y, w, h, colour, g=0, ep=1.0):
    """large volcano: furrowed slopes, snow-capped summit with a jagged edge, lava ridges"""
    r = np.random.default_rng(g)
    G = np.vstack(
        [
            quadratic((x - w / 2, y), (x - w * 0.16, y - h * 0.30), (x - w * 0.035, y - h)),
            quadratic((x + w * 0.04, y - h * 0.985), (x + w * 0.15, y - h * 0.34), (x + w / 2, y)),
        ]
    )
    fill(o, G, colour)
    fill(
        o,
        np.vstack([quadratic((x + w * 0.04, y - h * 0.985), (x + w * 0.15, y - h * 0.34), (x + w / 2, y)), [(x + w * 0.10, y), (x + w * 0.02, y - h * 0.5)]]),
        shade(colour, -0.16),
    )
    hn = h * 0.36
    N = [(x - w * 0.035, y - h), (x + w * 0.04, y - h * 0.985)]
    b = (
        [(x + w * 0.115, y - h + hn * 1.0)]
        + [(x + w * (0.09 - 0.033 * k), y - h + hn * (0.72 + (0.34 if k % 2 else 0) + r.uniform(-0.06, 0.06))) for k in range(7)]
        + [(x - w * 0.125, y - h + hn * 1.0)]
    )
    fill(o, N + b, bgr("#f6f3ea"))
    for k in range(5):
        x0 = x + w * (-0.30 + 0.15 * k)
        stroke(o, quadratic((x + w * (-0.02 + 0.012 * k), y - h * 0.58), (x0 * 0.5 + x * 0.5, y - h * 0.25), (x0, y)), shade(colour, -0.30), ep)
    stroke(o, G, shade(colour, -0.5), ep * 1.3)


def chimney(o, x, y, h, body=None, hat=None, ep=1.0, door=True):
    """fairy chimney: light cone, darker rock cap, a black door"""
    body = body or bgr("#e6d3b0")
    hat = hat or bgr("#8f7663")
    c = [
        (x - h * 0.22, y),
        (x - h * 0.13, y - h * 0.40),
        (x - h * 0.085, y - h * 0.64),
        (x + h * 0.085, y - h * 0.64),
        (x + h * 0.13, y - h * 0.40),
        (x + h * 0.22, y),
    ]
    fill(o, c, body)
    fill(
        o,
        [(x + h * 0.02, y - h * 0.64), (x + h * 0.085, y - h * 0.64), (x + h * 0.13, y - h * 0.40), (x + h * 0.22, y), (x + h * 0.08, y)],
        shade(body, -0.13),
    )
    stroke(o, c, SEPIA, ep)
    k = _curve([(x - h * 0.15, y - h * 0.60), (x - h * 0.10, y - h * 0.78), (x, y - h), (x + h * 0.10, y - h * 0.78), (x + h * 0.15, y - h * 0.60)], 6, False)
    fill(o, k, hat)
    stroke(o, k, SEPIA, ep, True)
    if door:
        ellipse(o, x - h * 0.01, y - h * 0.16, h * 0.045, h * 0.075, bgr("#2b1f18"))
        disc(o, x + h * 0.03, y - h * 0.42, h * 0.028, bgr("#2b1f18"))


def house(o, x, y, s, colour=None, ep=1.0, roof=None):
    """cubic house in three-quarter view: front, side in shadow, flat roof"""
    colour = colour or bgr("#ecdcb8")
    dx, dy = s * 0.38, -s * 0.22
    h = s * 0.72
    fill(o, [(x, y), (x + s, y), (x + s, y - h), (x, y - h)], colour)
    fill(o, [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + dy - h), (x + s, y - h)], shade(colour, -0.22))
    fill(o, [(x, y - h), (x + s, y - h), (x + s + dx, y - h + dy), (x + dx, y - h + dy)], roof or shade(colour, 0.35))
    for p in (
        [(x, y), (x + s, y), (x + s, y - h), (x, y - h)],
        [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + dy - h), (x + s, y - h)],
        [(x, y - h), (x + s, y - h), (x + s + dx, y - h + dy), (x + dx, y - h + dy)],
    ):
        stroke(o, p, SEPIA, ep, True)
    fill(o, [(x + s * 0.40, y), (x + s * 0.40, y - h * 0.42), (x + s * 0.62, y - h * 0.42), (x + s * 0.62, y)], bgr("#3a2a20"))
    for wx in (0.14, 0.74):
        fill(
            o,
            [(x + s * wx, y - h * 0.52), (x + s * wx, y - h * 0.78), (x + s * (wx + 0.13), y - h * 0.78), (x + s * (wx + 0.13), y - h * 0.52)],
            bgr("#3a2a20"),
        )


def minaret(o, x, y, h, ep=1.0):
    """a minaret: slender shaft, balcony, pointed cap; (x, y) = foot, h = height"""
    w = h * 0.055
    fill(o, [(x - w, y), (x - w * 0.8, y - h * 0.78), (x + w * 0.8, y - h * 0.78), (x + w, y)], bgr("#f0e6cc"))
    stroke(o, [(x - w, y), (x - w * 0.8, y - h * 0.78), (x + w * 0.8, y - h * 0.78), (x + w, y)], SEPIA, ep)
    fill(o, [(x - w * 1.9, y - h * 0.60), (x + w * 1.9, y - h * 0.60), (x + w * 1.5, y - h * 0.66), (x - w * 1.5, y - h * 0.66)], bgr("#c9b48a"))
    stroke(o, [(x - w * 1.9, y - h * 0.60), (x + w * 1.9, y - h * 0.60), (x + w * 1.5, y - h * 0.66), (x - w * 1.5, y - h * 0.66)], SEPIA, ep, True)
    fill(o, [(x - w * 1.1, y - h * 0.78), (x, y - h), (x + w * 1.1, y - h * 0.78)], bgr("#6f8fa8"))
    stroke(o, [(x - w * 1.1, y - h * 0.78), (x, y - h), (x + w * 1.1, y - h * 0.78)], SEPIA, ep, True)


def dome(o, x, y, r, colour=None, ep=1.0):
    """dome on a drum (mosque, church)"""
    colour = colour or bgr("#9fb3bd")
    fill(o, [(x - r, y), (x + r, y), (x + r, y - r * 0.5), (x - r, y - r * 0.5)], bgr("#ecdcb8"))
    stroke(o, [(x - r, y), (x + r, y), (x + r, y - r * 0.5), (x - r, y - r * 0.5)], SEPIA, ep, True)
    t = np.linspace(math.pi, 2 * math.pi, 24)
    c = np.stack([x + r * 1.08 * np.cos(t), y - r * 0.5 + r * 1.0 * np.sin(t)], 1)
    fill(o, c, colour)
    fill(o, np.stack([x - r * 0.25 + r * 0.55 * np.cos(t), y - r * 0.62 + r * 0.62 * np.sin(t)], 1), shade(colour, 0.30))
    stroke(o, c, SEPIA, ep, True)
    stroke(o, [(x, y - r * 1.5), (x, y - r * 1.78)], SEPIA, ep)


def tree(o, x, y, h, kind="cypress", ep=1.0):
    """a tree h high, its foot at (x, y); genre: "cypres" (cypress), "peuplier" (poplar) or "rond" (round crown)"""
    if kind == "cypress":
        p = placed(blade((0, 0.12), (0, 0.5), (0, 1.0), 0.13, tip=0.55), x, y, h)
        fill(o, p, bgr("#3f6a4a"))
        fill(o, placed(blade((-0.03, 0.2), (-0.04, 0.5), (-0.01, 0.9), 0.05, tip=0.6), x, y, h), bgr("#5b8a5e"))
        stroke(o, p, bgr("#27402e"), ep, True)
    elif kind == "poplar":
        p = placed(blade((0, 0.15), (0, 0.5), (0, 1.0), 0.09, tip=0.7), x, y, h)
        fill(o, p, bgr("#8aa35c"))
        stroke(o, p, bgr("#4f6638"), ep, True)
    else:
        disc(o, x, y - h * 0.62, h * 0.34, bgr("#6f9a5a"))
        disc(o, x - h * 0.08, y - h * 0.70, h * 0.17, bgr("#93b874"))
        disc(o, x, y - h * 0.62, h * 0.34, bgr("#3f5d36"), ep)
    stroke(o, [(x, y), (x, y - h * (0.16 if kind != "rounded" else 0.30))], bgr("#5a3d28"), max(1.0, ep * 1.4))


def balloon(o, x, y, r, c1=TOMATO, c2=OCHRE, ep=1.0):
    """hot-air balloon: envelope with gores in two colors, basket"""
    t = np.linspace(0, 2 * math.pi, 60)

    def env(k):
        xs = np.sin(t) * r * k
        ys = -np.cos(t) * r
        ys = np.where(ys > 0, ys * 1.38, ys)
        xs = np.where(ys > 0, xs * (1 - 0.62 * (np.maximum(ys, 0) / (r * 1.38)) ** 1.5), xs)
        return np.stack([x + xs, y + ys], 1)

    for i, k in enumerate((1.0, 0.72, 0.40, 0.12)):
        fill(o, env(k), c1 if i % 2 == 0 else c2)
    stroke(o, env(1.0), SEPIA, ep, True)
    b = r * 0.20
    for sg in (-1, 1):
        stroke(o, [(x + sg * r * 0.30, y + r * 1.30), (x + sg * b * 0.8, y + r * 1.66)], SEPIA, ep)
    fill(o, [(x - b, y + r * 1.66), (x + b, y + r * 1.66), (x + b * 0.8, y + r * 1.95), (x - b * 0.8, y + r * 1.95)], bgr("#7a5a3a"))
    stroke(o, [(x - b, y + r * 1.66), (x + b, y + r * 1.66), (x + b * 0.8, y + r * 1.95), (x - b * 0.8, y + r * 1.95)], SEPIA, ep, True)


def castle_rock(o, x, y, w, h, g=0, ep=1.0):
    """rock spire pierced with windows (Uçhisar, Ortahisar) above a few houses"""
    r = np.random.default_rng(g)
    c = _curve(
        [
            (x - w * 0.5, y),
            (x - w * 0.40, y - h * 0.45),
            (x - w * 0.22, y - h * 0.70),
            (x - w * 0.12, y - h * 0.98),
            (x + w * 0.06, y - h),
            (x + w * 0.16, y - h * 0.76),
            (x + w * 0.34, y - h * 0.55),
            (x + w * 0.5, y),
        ],
        7,
        False,
    )
    fill(o, c, bgr("#d8c29c"))
    fill(
        o,
        np.vstack([quadratic((x + w * 0.06, y - h), (x + w * 0.26, y - h * 0.6), (x + w * 0.5, y)), [(x + w * 0.22, y), (x + w * 0.04, y - h * 0.6)]]),
        bgr("#bfa783"),
    )
    stroke(o, c, SEPIA, ep)
    for _ in range(16):
        a, b = r.uniform(-0.30, 0.30), r.uniform(0.18, 0.86)
        if abs(a) < 0.42 * (1 - b) + 0.08:
            ellipse(o, x + a * w, y - b * h, w * 0.020, w * 0.030, bgr("#33251c"))
    for i, dx in enumerate((-0.52, -0.22, 0.12, 0.40)):
        house(o, x + dx * w, y + h * (0.10 if i % 2 else 0.04), w * 0.17, ep=ep)


def red_church(o, x, y, s, ep=1.0):
    """Kızıl Kilise (the Red Church): red stone nave, octagonal drum and conical roof"""
    R1, R2 = bgr("#b4674c"), bgr("#93503a")
    fill(o, [(x - s * 0.5, y), (x + s * 0.3, y), (x + s * 0.3, y - s * 0.42), (x - s * 0.1, y - s * 0.62), (x - s * 0.5, y - s * 0.42)], R1)
    fill(o, [(x + s * 0.3, y), (x + s * 0.58, y - s * 0.12), (x + s * 0.58, y - s * 0.50), (x + s * 0.3, y - s * 0.42)], R2)
    for p in (
        [(x - s * 0.5, y), (x + s * 0.3, y), (x + s * 0.3, y - s * 0.42), (x - s * 0.1, y - s * 0.62), (x - s * 0.5, y - s * 0.42)],
        [(x + s * 0.3, y), (x + s * 0.58, y - s * 0.12), (x + s * 0.58, y - s * 0.50), (x + s * 0.3, y - s * 0.42)],
    ):
        stroke(o, p, SEPIA, ep, True)
    fill(o, [(x - s * 0.02, y - s * 0.48), (x + s * 0.30, y - s * 0.48), (x + s * 0.30, y - s * 0.80), (x - s * 0.02, y - s * 0.80)], R1)
    fill(o, [(x - s * 0.06, y - s * 0.80), (x + s * 0.34, y - s * 0.80), (x + s * 0.14, y - s * 1.08)], R2)
    stroke(
        o,
        [
            (x - s * 0.02, y - s * 0.48),
            (x - s * 0.02, y - s * 0.80),
            (x - s * 0.06, y - s * 0.80),
            (x + s * 0.14, y - s * 1.08),
            (x + s * 0.34, y - s * 0.80),
            (x + s * 0.30, y - s * 0.80),
            (x + s * 0.30, y - s * 0.48),
        ],
        SEPIA,
        ep,
    )
    for wx in (-0.34, -0.12, 0.10):
        ellipse(o, x + s * wx, y - s * 0.20, s * 0.045, s * 0.10, bgr("#33251c"))
    ellipse(o, x + s * 0.14, y - s * 0.64, s * 0.04, s * 0.08, bgr("#33251c"))


def caravanserai(o, x, y, s, ep=1.0):
    """Sarıhan: square enclosure in three-quarter view, large carved portal, courtyard"""
    P1, P2, P3 = bgr("#e2c690"), bgr("#c6a56c"), bgr("#f0deb0")
    dx, dy = s * 0.45, -s * 0.26
    h = s * 0.34
    fill(o, [(x + dx - s * 0.5, y + dy - h), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5 + dx, y + dy), (x - s * 0.5 + dx, y + dy)], P2)
    fill(o, [(x - s * 0.5, y - h), (x + s * 0.5, y - h), (x + s * 0.5 + dx, y - h + dy), (x - s * 0.5 + dx, y - h + dy)], P3)
    fill(
        o,
        [
            (x - s * 0.38, y - h * 0.96),
            (x + s * 0.40, y - h * 0.96),
            (x + s * 0.40 + dx * 0.72, y - h * 0.96 + dy * 0.72),
            (x - s * 0.38 + dx * 0.72, y - h * 0.96 + dy * 0.72),
        ],
        bgr("#cdb88c"),
    )
    fill(o, [(x - s * 0.5, y), (x + s * 0.5, y), (x + s * 0.5, y - h), (x - s * 0.5, y - h)], P1)
    fill(o, [(x + s * 0.5, y), (x + s * 0.5 + dx, y + dy), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5, y - h)], P2)
    for p in (
        [(x - s * 0.5, y), (x + s * 0.5, y), (x + s * 0.5, y - h), (x - s * 0.5, y - h)],
        [(x + s * 0.5, y), (x + s * 0.5 + dx, y + dy), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5, y - h)],
        [(x - s * 0.5, y - h), (x + s * 0.5, y - h), (x + s * 0.5 + dx, y - h + dy), (x - s * 0.5 + dx, y - h + dy)],
    ):
        stroke(o, p, SEPIA, ep, True)
    fill(o, [(x - s * 0.13, y), (x - s * 0.13, y - h * 1.28), (x + s * 0.13, y - h * 1.28), (x + s * 0.13, y)], P3)
    stroke(o, [(x - s * 0.13, y), (x - s * 0.13, y - h * 1.28), (x + s * 0.13, y - h * 1.28), (x + s * 0.13, y)], SEPIA, ep)
    a = _curve([(x - s * 0.07, y), (x - s * 0.07, y - h * 0.62), (x, y - h * 0.95), (x + s * 0.07, y - h * 0.62), (x + s * 0.07, y)], 6, False)
    fill(o, a, bgr("#4a3526"))
    stroke(o, [(x - s * 0.10, y - h * 1.10), (x + s * 0.10, y - h * 1.10)], TOMATO, ep * 1.5)
    for k in range(-4, 5):
        if abs(k) > 1:
            stroke(o, [(x + k * s * 0.1, y - h * 0.98), (x + k * s * 0.1, y - h * 0.72)], P2, ep)


def tent(o, x, y, s, ep=1.0):
    """a bivouac tent s wide, its base at (x, y)"""
    c = [(x - s * 0.5, y), (x - s * 0.12, y - s * 0.52), (x, y - s * 0.80), (x + s * 0.12, y - s * 0.52), (x + s * 0.5, y)]
    fill(o, c, bgr("#f1ead8"))
    fill(o, [(x, y - s * 0.80), (x + s * 0.12, y - s * 0.52), (x + s * 0.5, y), (x + s * 0.1, y)], bgr("#d9cfb8"))
    stroke(o, c, SEPIA, ep)
    fill(o, [(x - s * 0.06, y), (x, y - s * 0.36), (x + s * 0.07, y)], bgr("#4a3526"))
    stroke(o, [(x, y - s * 0.80), (x, y - s * 0.98)], SEPIA, ep)
    fill(o, [(x - s * 0.02, y - s * 0.98), (x + s * 0.16, y - s * 0.93), (x - s * 0.02, y - s * 0.88)], TOMATO)


def sheep(o, x, y, s, ep=1.0):
    """a sheep s long, its feet at (x, y)"""
    for dx, dy in ((-0.25, 0), (0, -0.08), (0.25, 0), (-0.1, 0.06), (0.12, 0.06)):
        disc(o, x + dx * s, y - s * 0.35 + dy * s, s * 0.22, bgr("#f3eee0"))
    stroke(
        o,
        _curve(
            [
                (x - s * 0.45, y - s * 0.30),
                (x - s * 0.25, y - s * 0.58),
                (x, y - s * 0.64),
                (x + s * 0.28, y - s * 0.56),
                (x + s * 0.44, y - s * 0.30),
                (x + s * 0.2, y - s * 0.10),
                (x - s * 0.25, y - s * 0.10),
            ],
            6,
        ),
        SEPIA,
        ep,
        True,
    )
    ellipse(o, x + s * 0.50, y - s * 0.42, s * 0.13, s * 0.10, bgr("#2b1f18"), 25)
    for dx in (-0.22, 0.2):
        stroke(o, [(x + dx * s, y - s * 0.12), (x + dx * s, y)], bgr("#2b1f18"), max(1.0, ep * 1.3))


def jar(o, x, y, s, colour=None, ep=1.0):
    """red clay jar from Avanos"""
    colour = colour or bgr("#b8603f")
    c = _curve(
        [
            (x - s * 0.12, y),
            (x - s * 0.30, y - s * 0.30),
            (x - s * 0.26, y - s * 0.62),
            (x - s * 0.10, y - s * 0.80),
            (x - s * 0.13, y - s * 0.96),
            (x + s * 0.13, y - s * 0.96),
            (x + s * 0.10, y - s * 0.80),
            (x + s * 0.26, y - s * 0.62),
            (x + s * 0.30, y - s * 0.30),
            (x + s * 0.12, y),
        ],
        6,
    )
    fill(o, c, colour)
    fill(o, placed(blade((-0.14, 0.25), (-0.20, 0.45), (-0.12, 0.68), 0.035, tip=1.0), x, y, s), shade(colour, 0.35))
    stroke(o, c, SEPIA, ep, True)
    stroke(o, [(x - s * 0.25, y - s * 0.52), (x + s * 0.25, y - s * 0.52)], shade(colour, -0.3), ep)


def dovecote(o, x, y, s, ep=1.0):
    """section of cliff with dovecotes: small square windows outlined in red paint"""
    c = _curve(
        [
            (x - s * 0.6, y),
            (x - s * 0.55, y - s * 0.55),
            (x - s * 0.30, y - s * 0.80),
            (x + s * 0.05, y - s * 0.72),
            (x + s * 0.35, y - s * 0.86),
            (x + s * 0.58, y - s * 0.50),
            (x + s * 0.6, y),
        ],
        7,
        False,
    )
    fill(o, c, bgr("#e9dcc0"))
    fill(
        o,
        np.vstack([quadratic((x + s * 0.35, y - s * 0.86), (x + s * 0.56, y - s * 0.5), (x + s * 0.6, y)), [(x + s * 0.38, y), (x + s * 0.30, y - s * 0.5)]]),
        bgr("#d2c2a0"),
    )
    stroke(o, c, SEPIA, ep)
    R = bgr("#a5402f")
    for wx, wy in ((-0.36, 0.40), (-0.08, 0.46), (0.22, 0.44), (-0.22, 0.16), (0.08, 0.18)):
        cx, cy, a = x + wx * s, y - wy * s, s * 0.075
        fill(o, [(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a)], bgr("#f4ecd8"))
        stroke(o, [(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a)], R, max(1.0, ep * 1.4), True)
        stroke(o, [(cx - a * 1.5, cy + a * 1.5), (cx + a * 1.5, cy + a * 1.5)], R, ep)
        for k in (-1, 0, 1):
            stroke(o, [(cx + k * a, cy + a), (cx + k * a, cy + a * 1.5)], R, ep)
        fill(o, [(cx - a * 0.4, cy - a * 0.4), (cx + a * 0.4, cy - a * 0.4), (cx + a * 0.4, cy + a * 0.4), (cx - a * 0.4, cy + a * 0.4)], bgr("#2b1f18"))


def underground_city(o, x, y, s, ep=1.0):
    """Derinkuyu: the underground city in cross-section, light galleries in the dark earth, ladders"""
    t = np.linspace(0, math.pi, 30)
    c = np.stack([x + s * 0.62 * np.cos(t), y - s * 0.10 + s * 0.62 * np.sin(t)], 1)
    fill(o, c, bgr("#7a5a44"))
    stroke(o, c, SEPIA, ep, True)
    G = bgr("#e8d6b0")
    for x0, x1, yy in ((-0.42, 0.40, 0.02), (-0.34, 0.12, 0.17), (-0.08, 0.30, 0.32), (-0.14, 0.10, 0.44)):
        cv2.line(o, (int(x + x0 * s), int(y + yy * s)), (int(x + x1 * s), int(y + yy * s)), G, max(2, int(s * 0.075)), cv2.LINE_AA)
    for xx, y0, y1 in ((-0.25, 0.02, 0.17), (0.06, 0.17, 0.32), (0.30, 0.02, 0.32), (0, 0.32, 0.44)):
        cv2.line(o, (int(x + xx * s), int(y + y0 * s)), (int(x + xx * s), int(y + y1 * s)), G, max(2, int(s * 0.045)), cv2.LINE_AA)
    fill(o, [(x - s * 0.66, y - s * 0.10), (x + s * 0.66, y - s * 0.10), (x + s * 0.66, y - s * 0.15), (x - s * 0.66, y - s * 0.15)], bgr("#cdb98f"))
    stroke(o, [(x - s * 0.66, y - s * 0.15), (x + s * 0.66, y - s * 0.15)], SEPIA, ep)
    house(o, x - s * 0.40, y - s * 0.15, s * 0.22, ep=ep)
    house(o, x + s * 0.10, y - s * 0.15, s * 0.26, ep=ep)


def river(o, pts, width, colour=None, ep=1.0, g=0):
    """painted river: muted blue ribbon, inked banks, small white scale-like waves"""
    colour = colour or bgr("#6f9fb8")
    c = _curve(pts, 14, False)
    cv2.polylines(o, [np.int32(c)], False, shade(colour, -0.35), int(width + 2 * max(1, ep)), cv2.LINE_AA)
    cv2.polylines(o, [np.int32(c)], False, colour, int(width), cv2.LINE_AA)
    cv2.polylines(o, [np.int32(c)], False, shade(colour, 0.25), max(1, int(width * 0.35)), cv2.LINE_AA)
    r = np.random.default_rng(g)
    for i in range(4, len(c) - 4, max(3, int(len(c) / 60))):
        d = c[i + 1] - c[i - 1]
        d /= max(1e-6, np.linalg.norm(d))
        nn = np.array([-d[1], d[0]])
        p = c[i] + nn * width * r.uniform(-0.25, 0.25)
        stroke(o, quadratic(p - d * width * 0.28, p + nn * width * 0.16, p + d * width * 0.28, 6), bgr("#eef2ee"), ep)


def dashed_route(o, pts, colour, ep, step):
    """route: small spaced red dashes, along a smooth curve"""
    c = _curve(pts, 16, False)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    d = 0.0
    while d < L[-1]:
        a = np.array([np.interp(d, L, c[:, 0]), np.interp(d, L, c[:, 1])])
        b = np.array([np.interp(min(L[-1], d + step * 0.55), L, c[:, 0]), np.interp(min(L[-1], d + step * 0.55), L, c[:, 1])])
        cv2.line(o, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, int(max(2, ep)), cv2.LINE_AA)
        d += step


def compass_rose(o, x, y, r, ep=1.0):
    """a compass rose of radius r: eight two-coloured points, ringed"""
    for k in range(8):
        a = math.radians(45 * k)
        l = r * (1.0 if k % 2 == 0 else 0.58)
        for sg, c in ((-1, COBALT if k % 2 == 0 else TOMATO), (1, GOLD)):
            b = a + sg * math.radians(22.5)
            p = [(x, y), (x + l * math.sin(a), y - l * math.cos(a)), (x + r * 0.20 * math.sin(b), y - r * 0.20 * math.cos(b))]
            fill(o, p, c)
            stroke(o, p, SEPIA, ep, True)
    disc(o, x, y, r * 0.10, ENAMEL)
    disc(o, x, y, r * 0.10, SEPIA, ep)
    disc(o, x, y, r * 1.12, SEPIA, ep)
    disc(o, x, y, r * 1.18, DARK_GOLD, ep * 1.5)
