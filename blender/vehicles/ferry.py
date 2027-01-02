"""ferry.py: a small lake ferry of 26 m, two decks, a wheelhouse and its passengers in life jackets.

Not a scene on its own: fleet.py places it ("kind": "ferry"). Metres, bow towards +x, waterline at z = 0.

    ferry(scene, passengers=True) -> (parent object, [])
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_parts import Parts, torus_profile
from passengers import Crowd, bystander

STERN, BOW, HALF_WIDTH = -13.0, 13.5, 3.6
CABIN = (-11.0, 4.2, 2.75)  # x from, x to, half width
LOWER_DECK, UPPER_DECK = 1.80, 4.25
FLOOR = UPPER_DECK + 0.215  # where one stands on the upper deck
WHEELHOUSE = (1.1, 3.7, 1.35)
STATIONS = np.linspace(STERN, BOW, 60)


def half_width(x):
    """Half width of the hull at x: it closes at the bow and narrows a little at the stern."""
    t = np.clip((x - 5.5) / (BOW - 5.5), 0, 1)
    return HALF_WIDTH * (1 - t**2.3 * 0.992) * (1 - 0.05 * np.clip((-9 - x) / 4, 0, 1))


def deck_height(x):
    """Height of the main deck at x: it rises towards the bow."""
    return 1.75 + 1.05 * np.clip((x - 3) / 10.5, 0, 1) ** 1.8 + 0.10 * np.clip((-8 - x) / 5, 0, 1)


def _materials(parts):
    p = parts.paint
    return {
        "white": p("white", (0.72, 0.73, 0.71), 0.42, 0, 0.1, 0.55, grain=0.9, dirt=0.3),
        "blue": p("blue", (0.022, 0.105, 0.25), 0.38, 0, 0.15, 0.75, grain=1.2),
        "deck": p("deck", (0.20, 0.030, 0.020), 0.55, 0, 0, 0.45, (0.12, 0.07, 0.05), 0.8),
        "red": p("red", (0.48, 0.028, 0.022), 0.35, 0, 0.2, 0.35, grain=1.5),
        "glass": p("glass", (0.012, 0.016, 0.018), 0.04, 0, 1, dirt=0),
        "black": p("black", (0.015, 0.015, 0.015), 0.8),
        "buoy": p("buoy", (0.80, 0.13, 0.02), 0.5),
        "wood": p("wood", (0.16, 0.07, 0.035), 0.6),
        "steel": p("steel", (0.35, 0.35, 0.34), 0.35, 0.8),
        "rope": p("rope", (0.5, 0.47, 0.4), 0.9),
    }


def _hull(parts, parent, m):
    x = STATIONS

    def strip(side, levels):
        """A strake of the hull: levels = [(height, share of the half width)], the height counted from 0 at the waterline to 1 at the deck."""
        return [[(a, side * half_width(a) * f, z * (deck_height(a) if z > 0 else 1)) for z, f in levels] for a in x]

    bow = x[x > 4.5]
    for s in (-1, 1):
        parts.loft(strip(s, [(-1.0, 0.35), (-0.6, 0.72), (0.0, 0.90), (0.12, 0.915), (0.30, 0.935)]), m["blue"], parent, "bottom")
        parts.loft(strip(s, [(0.30, 0.935), (0.55, 0.965), (0.80, 0.99), (1.0, 1.0)]), m["white"], parent, "hull")
        rail = [(0.05, -0.06), (0.10, 0), (0.05, 0.06), (-0.05, 0.06)]
        parts.loft([[(a, s * (half_width(a) + o), deck_height(a) + z) for o, z in rail] for a in x], m["blue"], parent, "rubbing_strake", closed=True)
        parts.loft([[(a, s * half_width(a), deck_height(a) + z) for z in (0, 0.75)] for a in bow], m["white"], parent, "bulwark")
        cap = [(0.04, 0.72), (0.04, 0.80), (-0.05, 0.80)]
        parts.loft([[(a, s * (half_width(a) + o), deck_height(a) + z) for o, z in cap] for a in bow], m["blue"], parent, "bulwark_cap", closed=True)
        for a in np.arange(-11.5, 10, 2.3):  # old tyres hung as fenders
            y, z = half_width(a), deck_height(a)
            fender = parts.empty("fender", parent, (a, s * (y + 0.16), z - 0.55))
            parts.turned(torus_profile(0.34, 0.11), m["black"], fender, 24, "fender")
            parts.tube([(a, s * (y + 0.10), z - 0.2), (a, s * (y + 0.03), z + 0.1)], 0.012, m["rope"], parent)
    shape = ((-1.0, 0.35), (0.0, 0.9), (0.3, 0.935), (1.0, 1.0))
    transom = [(STERN, s * half_width(STERN) * f, z * (deck_height(STERN) if z > 0 else 1)) for s in (-1, 1) for z, f in shape]
    parts.mesh("transom", transom, [(0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3)], m["white"], parent, False)
    deck = [[(a, -half_width(a) + 0.02, deck_height(a) - 0.02), (a, 0, deck_height(a) + 0.03), (a, half_width(a) - 0.02, deck_height(a) - 0.02)] for a in x]
    parts.loft(deck, m["deck"], parent, "main_deck")


def _cabin(parts, parent, m):
    """The white cabin of the main deck and the red open deck above it."""
    x0, x1, w = CABIN
    low, high = LOWER_DECK, UPPER_DECK
    parts.box((x0, x1), (-w, w), (low, high - 0.10), m["white"], parent, 0.05, "cabin")
    parts.box((x0 - 1.1, x1 + 0.9), (-3.55, 3.55), (high - 0.12, high - 0.02), m["wood"], parent, 0, "ceiling")
    parts.box((x0 - 1.12, x1 + 0.92), (-3.57, 3.57), (high - 0.05, high + 0.20), m["blue"], parent, 0.02, "fascia")
    parts.box((x0 - 1.0, x1 + 0.8), (-3.45, 3.45), (high + 0.12, FLOOR), m["deck"], parent, 0, "upper_deck")
    for s in (-1, 1):
        for k, x in enumerate(np.arange(x0 + 1.2, x1 - 0.8, 1.9)):
            if k == 3:
                parts.box((x - 0.42, x + 0.42), (s * w - 0.02, s * w + 0.03), (low + 0.05, low + 2.0), m["red"], parent, 0.01, "door")
                parts.box((x - 0.34, x + 0.34), (s * w - 0.01, s * w + 0.045), (low + 1.05, low + 1.85), m["glass"], parent)
            else:
                frame = m["red"] if k % 3 == 0 else m["steel"]
                parts.box((x - 0.60, x + 0.60), (s * w - 0.02, s * w + 0.035), (low + 0.92, low + 1.84), frame, parent, 0.02, "window_frame")
                parts.box((x - 0.53, x + 0.53), (s * w - 0.01, s * w + 0.045), (low + 0.99, low + 1.77), m["glass"], parent)
        for x in np.arange(x0 - 0.9, x1 + 0.9, 2.6):
            parts.tube([(x, s * 3.48, low - 0.05), (x, s * 3.48, high)], 0.045, m["blue"], parent)
    for y in (-1.5, 0, 1.5):
        parts.box((x1 - 0.02, x1 + 0.04), (y - 0.6, y + 0.6), (low + 0.95, low + 1.85), m["glass"], parent)


def _railing(parts, parent, material, points, z, closed=False, bars=3, height=1.02):
    """Horizontal bars along a line of (x, y) and a post every 1.25 m."""
    for k in range(bars):
        parts.tube([(x, y, z + height * (k + 1) / bars) for x, y in points], 0.030 if k == bars - 1 else 0.018, material, parent, closed)
    for (x0, y0), (x1, y1) in zip(points, points[1:] + (points[:1] if closed else [])):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 1.25))
        for i in range(n):
            x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            parts.tube([(x, y, z), (x, y, z + height)], 0.024, material, parent)


def _wheelhouse(parts, parent, m):
    x0, x1, w = WHEELHOUSE
    roof = FLOOR + 2.15
    parts.box((x0, x1), (-w, w), (FLOOR, FLOOR + 0.95), m["white"], parent, 0.03, "wheelhouse")
    parts.box((x0 + 0.04, x1 - 0.04), (-w + 0.04, w - 0.04), (FLOOR + 0.95, roof - 0.1), m["glass"], parent)
    for x in (x0, (x0 + x1) / 2, x1):
        for s in (-1, 1):
            parts.box((x - 0.06, x + 0.06), (s * w - 0.06, s * w + 0.06), (FLOOR, roof), m["red"], parent, 0.01)
    for y in (-0.45, 0.45):
        parts.box((x1 - 0.05, x1 + 0.03), (y - 0.05, y + 0.05), (FLOOR + 0.9, roof), m["red"], parent)
        parts.box((x0 - 0.03, x0 + 0.05), (y - 0.05, y + 0.05), (FLOOR + 0.9, roof), m["red"], parent)
    parts.box((x0 - 0.06, x1 + 0.06), (-w - 0.06, w + 0.06), (FLOOR + 0.88, FLOOR + 0.98), m["red"], parent, 0.01)
    parts.box((x0 - 0.45, x1 + 0.5), (-w - 0.4, w + 0.4), (roof - 0.08, roof + 0.12), m["red"], parent, 0.04, "roof")
    # mast, aerial and radar, then the funnel further back
    parts.tube([(2.2, 0, roof), (2.2, 0, roof + 3.0)], 0.04, m["white"], parent)
    parts.tube([(2.2, -0.9, roof + 1.9), (2.2, 0.9, roof + 1.9)], 0.02, m["white"], parent)
    parts.tube([(1.6, 0.8, roof), (1.6, 0.8, roof + 2.4)], 0.010, m["black"], parent)
    parts.box((2.35, 2.55), (-0.7, 0.7), (roof + 0.75, roof + 0.87), m["white"], parent, 0.03, "radar")
    parts.tube([(2.45, 0, roof), (2.45, 0, roof + 0.75)], 0.05, m["white"], parent)
    parts.box((-9.6, -8.5), (-0.55, 0.55), (FLOOR, FLOOR + 1.7), m["blue"], parent, 0.08, "funnel")
    parts.tube([(-9.2, 0.2, FLOOR + 1.6), (-9.25, 0.2, FLOOR + 2.25), (-9.45, 0.2, FLOOR + 2.4)], 0.09, m["black"], parent)


def _buoys(parts, parent, material):
    places = []
    for s in (-1, 1):
        places += [(x, s * 3.48, FLOOR + 0.55) for x in (-9.5, -5.0, -0.5)]
        places += [(3.0, s * (WHEELHOUSE[2] + 0.10), FLOOR + 0.5), (7.0, s * (half_width(7) + 0.10), deck_height(7) + 0.35)]
    for at in places:
        parts.turned(torus_profile(0.30, 0.075), material, parts.empty("buoy", parent, at), 30, "buoy")


def _people_on_deck(parts, parent, bench_paint, rng):
    """Two benches along the sides, mostly taken, three people standing, and the bags in the middle."""
    crowd = Crowd(parts)
    for s in (-1, 1):
        parts.box((-10.8, 0.2), (s * 2.95 - 0.22, s * 2.95 + 0.22), (FLOOR + 0.36, FLOOR + 0.42), bench_paint, parent, 0.01, "bench")
        for x in np.arange(-10.6, 0.2, 1.5):
            parts.box((x - 0.03, x + 0.03), (s * 2.95 - 0.18, s * 2.95 + 0.18), (FLOOR, FLOOR + 0.37), bench_paint, parent)
    n = 0
    for s in (-1, 1):
        for x in np.arange(-10.3, 0.1, 0.74):
            if rng.random() < 0.28:
                continue
            at = (x + rng.uniform(-0.08, 0.08), s * 2.92, FLOOR + 0.44)
            heading = -s * math.pi / 2 + rng.uniform(-0.3, 0.3)
            clothes = crowd.dress(rng)
            jacket = crowd.life_jacket if rng.random() < 0.7 else None
            hat = crowd.hats[rng.integers(2)] if rng.random() < 0.4 else None
            bystander(parts, parent, at, heading, clothes, True, jacket, hat, n)
            n += 1
    for x, y in ((-2.0, 0.6), (-4.4, -0.4), (4.6, -1.8)):
        heading = rng.uniform(-3, 3)
        bystander(parts, parent, (x, y, FLOOR), heading, crowd.dress(rng), False, None, crowd.hats[0], 90 + n)
        n += 1
    colours = ((0.03, 0.03, 0.035), (0.05, 0.07, 0.12), (0.22, 0.02, 0.02), (0.10, 0.11, 0.10))
    bags = [parts.paint(f"bag{i}", c, 0.8) for i, c in enumerate(colours)]
    for _ in range(22):
        bag = parts.box((-0.17, 0.17), (-0.24, 0.24), (0, 0.52), bags[rng.integers(4)], parent, 0.11, "bag")
        bag.location = (rng.uniform(-8, -1), rng.normal() * 0.55, FLOOR + 0.02)
        bag.rotation_euler = (rng.uniform(-0.5, 0.5), rng.uniform(-1.3, 0.3), rng.uniform(0, 6))


def ferry(scene, passengers=True):
    """Build the ferry -> (parent object, []): a boat has no wheels."""
    parts = Parts(scene)
    parent = parts.empty("ferry")
    m = _materials(parts)
    _hull(parts, parent, m)
    _cabin(parts, parent, m)
    x0, x1, _ = CABIN
    _railing(parts, parent, m["blue"], [(x0 - 0.95, -3.4), (x1 + 0.75, -3.4), (x1 + 0.75, 3.4), (x0 - 0.95, 3.4)], FLOOR, True)
    _railing(parts, parent, m["blue"], [(4.4, -3.45), (-12.8, -3.4), (-12.8, 3.4), (4.4, 3.45)], 1.82, height=0.95)
    _wheelhouse(parts, parent, m)
    _buoys(parts, parent, m["buoy"])
    if passengers:
        _people_on_deck(parts, parent, m["blue"], np.random.default_rng(2))
    return parent, []
