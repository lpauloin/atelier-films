"""small_boat.py: an open wooden boat of 8.8 m with an outboard motor, a helmsman and up to twelve passengers on its benches.

Not a scene on its own: fleet.py places it ("kind": "boat"). Metres, bow towards +x, waterline at z = 0.

    small_boat(scene, passengers=12, name="", font=None) -> (parent object, [])

name: painted on both sides of the hull; font: a font file, a plain one when it is not given.
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_parts import Parts
from passengers import Crowd, bystander

STERN, BOW = -4.3, 4.5
PROFILE = ((0, 0.0), (0.30, 0.10), (0.62, 0.26), (0.80, 0.50), (0.90, 0.74), (1.0, 1.0))  # half section: (share of the half width, share of the height)
BENCHES = np.linspace(-3.0, 1.7, 6)


def hull_lines(n=70):
    """x, half width, height of the gunwale and height of the keel along the boat."""
    x = np.linspace(STERN, BOW, n)
    t = (x - STERN) / (BOW - STERN)
    aft = 0.84 + 0.16 * np.sin(t / 0.45 * np.pi / 2)
    fore = np.cos(np.clip((t - 0.45) / 0.55, 0, 1) ** 1.9 * np.pi / 2) ** 0.8
    half = 0.98 * np.where(t < 0.45, aft, fore) + 0.012
    gunwale = 0.52 + 0.05 * (1 - t) ** 2 + 0.72 * np.clip(t - 0.35, 0, 1) ** 1.9 / 0.65**1.9
    keel = -0.26 + 0.95 * np.clip((t - 0.74) / 0.26, 0, 1) ** 2.3
    return x, half, gunwale, keel


def _hull(parts, parent, outside, inside):
    x, half, gunwale, keel = hull_lines()
    stations = list(zip(x, half, gunwale, keel))
    for s in (-1, 1):
        parts.loft([[(a, s * w * f, k + (g - k) * q) for f, q in PROFILE] for a, w, g, k in stations], outside, parent, "hull")
        lining = [[(a, s * max(w * f - 0.045, 0), max(k + (g - k) * q, -0.02)) for f, q in PROFILE] for a, w, g, k in stations]
        parts.loft(lining, inside, parent, "lining")
        rail = [
            [(a, s * (w + 0.035), g - 0.05), (a, s * (w + 0.035), g + 0.015), (a, s * max(w - 0.075, 0), g + 0.015), (a, s * max(w - 0.075, 0), g - 0.05)]
            for a, w, g, _ in stations
        ]
        parts.loft(rail, inside, parent, "gunwale", closed=True)
    w, g, k = half[0], gunwale[0], keel[0]
    transom = [(STERN, -w, g), (STERN, w, g), (STERN, w * 0.8, k + 0.4), (STERN, 0, k), (STERN, -w * 0.8, k + 0.4)]
    parts.mesh("transom", transom, [(0, 1, 2, 3, 4)], outside, parent, False)
    parts.box((STERN, STERN + 0.05), (-w * 0.95, w * 0.95), (0.05, g), inside, parent)
    for a in BENCHES:
        y = np.interp(a, x, half) * 0.60
        parts.box((a - 0.14, a + 0.14), (-y, y), (0.24, 0.29), inside, parent, 0.01, "bench")
    foredeck = [(a, s * (np.interp(a, x, half) - 0.03), np.interp(a, x, gunwale) - 0.03) for a in np.linspace(3.35, 4.45, 12) for s in (-1, 1)]
    parts.mesh("foredeck", foredeck, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(11)], inside, parent)


def _name_on_hull(parts, parent, text, font, material):
    """The name, as a mesh bent onto the curve of each side."""
    x, half, gunwale, keel = hull_lines()
    for s in (-1, 1):
        c = bpy.data.curves.new("name", "FONT")
        c.body = text
        c.size = 0.30
        c.align_x = "CENTER"
        c.materials.append(material)
        if font:
            c.font = bpy.data.fonts.load(font)
        flat = parts.link(bpy.data.objects.new("name", c))
        bpy.context.view_layer.update()
        me = bpy.data.meshes.new_from_object(flat.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(flat)
        v = np.array([p.co[:] for p in me.vertices])
        a = 1.5 - s * v[:, 0]
        w, g, k = (np.interp(a, x, line) for line in (half, gunwale, keel))
        z = g - 0.34 + v[:, 1]
        share = np.interp(np.clip((z - k) / (g - k), 0, 1), [q for _, q in PROFILE], [f for f, _ in PROFILE])
        for p, co in zip(me.vertices, zip(a, s * (w * share + 0.006), z)):
            p.co = co
        me.materials.clear()
        me.materials.append(material)
        me.update()
        parts.link(bpy.data.objects.new("name", me), parent)


def small_boat(scene, passengers=12, name="", font=None):
    """Build the boat -> (parent object, [])."""
    parts = Parts(scene)
    parent = parts.empty("small_boat")
    rng = np.random.default_rng(6)
    crowd = Crowd(parts)
    outside = parts.paint("hull", (0.66, 0.60, 0.55), 0.45, 0, 0.1, 0.5, (0.26, 0.20, 0.15), 1.6, dirt=0.35)
    inside = parts.paint("lining", (0.20, 0.44, 0.66), 0.42, 0, 0.1, 0.25, (0.5, 0.5, 0.48), 2.0)
    black = parts.paint("black", (0.014, 0.014, 0.016), 0.35, 0, 0.5)
    grey = parts.paint("grey", (0.35, 0.36, 0.37), 0.4)
    _hull(parts, parent, outside, inside)
    parts.box((2.3, 2.9), (-0.26, 0.26), (0.22, 0.46), grey, parent, 0.03, "cool_box")
    # outboard motor, its tiller, and the one who holds it
    parts.box((STERN - 0.42, STERN - 0.05), (-0.15, 0.15), (0.55, 0.98), black, parent, 0.07, "motor")
    parts.box((STERN - 0.30, STERN - 0.14), (-0.06, 0.06), (-0.45, 0.56), grey, parent, 0.02)
    parts.tube([(STERN - 0.05, 0, 0.80), (STERN + 0.62, 0.10, 0.92)], 0.022, black, parent)
    helmsman = (crowd.skins[2], crowd.tops[5], crowd.bottoms[0], crowd.hairs[0])
    bystander(parts, parent, (STERN + 0.55, -0.30, 0.34), 0.15, helmsman, True, None, crowd.hats[1], 50)
    places = [(a, y) for a in BENCHES for y in (-0.42, 0.42)]
    for k, (a, y) in enumerate(places[:passengers]):
        heading = rng.uniform(-0.35, 0.35)
        clothes = crowd.dress(rng)
        hat = crowd.hats[rng.integers(2)] if rng.random() < 0.5 else None
        bystander(parts, parent, (a + 0.02, y * (1 if a < 1.5 else 0.8), 0.35), heading, clothes, True, None, hat, 60 + k)
    if name:
        _name_on_hull(parts, parent, name, font, parts.paint("lettering", (0.015, 0.018, 0.02), 0.6))
    return parent, []
