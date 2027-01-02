"""pickup.py: an old white double-cab pick-up, its bed open behind, with people sitting in it if the scene says so.

Not a scene on its own: fleet.py places it ("kind": "pickup"). Metres, front towards +x with the bumper at x = 0, wheels on
the ground at z = 0. Modelled to be seen from two metres behind the tailgate.

    pickup(scene, riders=None, tailgate=None) -> (parent object, [wheels])

tailgate: a picture of a real tailgate seen square on, 1.53 x 0.42 m; plain worn paint when it is not given.

riders: who sits in the bed; None = three invented people, [] = nobody. Each is a dictionary, points in metres in the frame of
the vehicle, angles in degrees (0 = looking forward, 90 = to the left):
    {"seat": "side", "x": -4.3, "side": 1, …}       on the edge of the bed, 1 = left, -1 = right, facing inwards; "turn": degrees,
                                                    "lean": [forward, outward], "grip": where the hand holds the edge, from x
    {"seat": "floor", "at": [x, y], "heading": …}   on the floor, knees up; "lean": how far the back leans
    {"hips", "neck", "heading", "hands", "legs"}    joint by joint ("hands": {"left", "right"}, "legs": {"left": [knee, ankle], …})
and for all: "look": direction of the face, "skin", "top", "bottom", "hair_colour": linear r, g, b, "sleeve" (share of the
upper arm), "trousers" (1 = to the knee, 2 = to the ankle), "hair": "short", "bun", "tail" or "curls", "beard": true.
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_materials import new_node
from bl_parts import Parts, new_material
from passengers import rider
from ride import ON_ROAD

AXLES, WHEEL_RADIUS = ON_ROAD["pickup"]
LIFT = 0.12  # the body stands this much higher than its drawing: an off-road suspension
WHEEL_CENTRE = WHEEL_RADIUS - LIFT  # seen from the body
TAILGATE = -4.86  # x of the tailgate
BED_TOP, TAILGATE_BOTTOM, BED_FLOOR = 0.92, 0.50, 0.52
HALF_WIDTH = 0.825
TAILGATE_HALF = 0.765
SOLE = BED_FLOOR + 0.04  # the feet of the riders
RIM_SEAT = BED_TOP + 0.115  # the hips of those who sit on the edge

RIDERS = [
    dict(
        seat="side", x=-4.25, side=1, turn=-15, lean=[0.05, 0.02], grip=-0.22, look=[1, 0.3, 0], top=[0.05, 0.17, 0.12], bottom=[0.09, 0.09, 0.10], trousers=1.9
    ),
    dict(seat="side", x=-3.75, side=-1, turn=5, grip=-0.2, look=[1, 0.4, 0], top=[0.55, 0.40, 0.09], bottom=[0.04, 0.07, 0.16], hair="tail", trousers=1.9),
    dict(
        seat="floor", at=[-4.0, 0.1], heading=10, look=[0.9, -0.5, 0.1], top=[0.34, 0.33, 0.31], bottom=[0.03, 0.03, 0.04], hair="bun", sleeve=0.9, trousers=1.6
    ),
]


def pose_of(r):
    """The joints of a rider from its description in the scenario: the "pose" of passengers.rider()."""
    pose = {k: r[k] for k in ("sleeve", "trousers", "hair", "beard", "shoulders") if k in r}
    pose["look"] = r.get("look", [1, 0, 0])
    seat = r.get("seat")
    if seat == "side":
        x, s, grip = r["x"], r["side"], r.get("grip", -0.2)
        lean = r.get("lean", [0, 0])
        holding = (x + grip, s * 0.74, RIM_SEAT - 0.06)
        resting = (x + 0.10, s * 0.34, RIM_SEAT + 0.02)
        left_holds = (s < 0) == (grip < 0)
        pose.update(
            hips=(x, s * 0.70, RIM_SEAT),
            neck=(x + lean[0], s * (0.66 + lean[1]), RIM_SEAT + 0.47),
            heading=-s * math.radians(90) + math.radians(r.get("turn", 0)),
            hands={1: holding if left_holds else resting, -1: resting if left_holds else holding},
            legs={
                1: ((x + 0.10, s * 0.27, RIM_SEAT - 0.02), (x + 0.12, s * 0.17, SOLE)),
                -1: ((x - 0.10, s * 0.27, RIM_SEAT - 0.02), (x - 0.08, s * 0.15, SOLE)),
            },
        )
    elif seat == "floor":
        heading = math.radians(r.get("heading", 0))
        ahead = np.array([math.cos(heading), math.sin(heading), 0])
        left = np.array([-ahead[1], ahead[0], 0])
        up = np.array([0, 0, 1.0])
        hips = np.array([*r["at"], SOLE + 0.09])
        knees = {s: hips + ahead * 0.36 + left * s * 0.10 + up * 0.27 for s in (1, -1)}
        pose.update(
            hips=hips,
            neck=hips - ahead * r.get("lean", 0.10) + up * 0.49,
            heading=heading,
            hands={s: knees[s] + up * 0.05 + ahead * 0.03 for s in (1, -1)},
            legs={s: (knees[s], hips + ahead * 0.62 + left * s * 0.10 - up * 0.09) for s in (1, -1)},
        )
    else:
        pose.update(
            hips=r["hips"],
            neck=r["neck"],
            heading=math.radians(r.get("heading", 0)),
            hands={1: r["hands"]["left"], -1: r["hands"]["right"]},
            legs={1: r["legs"]["left"], -1: r["legs"]["right"]},
        )
    return pose


def _seat_riders(parts, parent, riders):
    rng = np.random.default_rng(11)
    wardrobe = {}

    def cloth(kind, colour, roughness, dirt):
        key = (kind, *colour)
        if key not in wardrobe:
            wardrobe[key] = parts.paint(f"rider_{kind}", colour, roughness, dirt=dirt, grain=14.0)
        return wardrobe[key]

    for r in riders:
        materials = {
            "skin": cloth("skin", r.get("skin", [0.45, 0.24, 0.15]), 0.5, 0.14),
            "hair": cloth("hair", r.get("hair_colour", [0.018, 0.010, 0.007]), 0.62, 0.5),
            "top": cloth("top", r.get("top", [0.4, 0.4, 0.4]), 0.8, 0.14),
            "bottom": cloth("bottom", r.get("bottom", [0.05, 0.05, 0.06]), 0.8, 0.14),
        }
        rider(parts, parent, pose_of(r), materials, rng)
    for at, size, colour in (
        ((-3.74, -0.14, SOLE + 0.20), (0.14, 0.20, 0.20), (0.012, 0.012, 0.014)),
        ((-3.80, -0.14, SOLE + 0.16), (0.09, 0.15, 0.13), (0.45, 0.012, 0.020)),
    ):
        x, y, z = size
        parts.box((-x, x), (-y, y), (-z, z), cloth("bag", colour, 0.8, 0.14), parent, 0.07, "bag", at, (0.1, 0.35, 0.3))


def _lamp(name, colour, strength, roughness=0.12):
    """The ribbed plastic of a lamp, lit from inside."""
    m, nt, b = new_material(name)
    b.inputs["Base Color"].default_value = (*[v * 0.35 for v in colour], 1)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Coat Weight"].default_value = 1
    b.inputs["Emission Color"].default_value = (*colour, 1)
    b.inputs["Emission Strength"].default_value = strength
    ribs = new_node(nt, "ShaderNodeTexVoronoi")
    ribs.inputs["Scale"].default_value = 85
    nt.links.new(new_node(nt, "ShaderNodeTexCoord").outputs["Object"], ribs.inputs["Vector"])
    bump = new_node(nt, "ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.003
    nt.links.new(ribs.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    return m


def _materials(parts):
    p = parts.paint
    return {
        "white": p("white", (0.66, 0.67, 0.66), 0.34, 0, 0.3, 0.22, (0.22, 0.21, 0.20), 2.2, dirt=0.22),
        "chipped": p("chipped_white", (0.66, 0.66, 0.63), 0.5, 0, 0.05, 0.92, (0.06, 0.05, 0.045), 5.0, dirt=0.3),
        "bed": p("bed", (0.16, 0.16, 0.155), 0.6, 0, 0, 0.6, (0.05, 0.05, 0.05), 2.0),
        "black": p("black", (0.012, 0.012, 0.013), 0.5),
        "bumper": p("bumper", (0.10, 0.10, 0.10), 0.45, 0.2, 0, 0.3, (0.10, 0.05, 0.03), 2, dirt=0.3),
        "glass": p("glass", (0.006, 0.008, 0.009), 0.03, 0, 1, dirt=0),
        "rim": p("rim", (0.30, 0.30, 0.29), 0.45, 0.6, 0, 0.3),
        "tyre": p("tyre", (0.014, 0.014, 0.014), 0.85),
        "seal": p("seal", (0.01, 0.01, 0.01), 0.7),
        "tail_light": _lamp("tail_light", (1.0, 0.085, 0.018), 3.0),
        "bulb": _lamp("tail_bulb", (1.0, 0.30, 0.05), 5.0),
        "amber_light": _lamp("amber_light", (1.0, 0.16, 0.012), 1.2),
        "reversing_light": _lamp("reversing_light", (0.5, 0.48, 0.45), 0.02),
        "reflector": _lamp("reflector", (0.45, 0.004, 0.006), 0.25),
        "headlight": _lamp("headlight", (1.0, 0.88, 0.66), 40.0),
    }


def _side_panel(stations, side, top):
    """Sections of the flank: tucked in below, a crease at mid height, a round shoulder; it opens around the wheels."""
    sections = []
    for x in stations:
        low = 0.34
        for axle in AXLES:
            d = abs(x - axle)
            if d < 0.45:
                low = max(low, WHEEL_CENTRE + 0.01 + math.sqrt(0.45**2 - d * d))
        if x < -4.2:
            low = max(low, 0.34 + 0.10 * min(1, (-4.2 - x) / 0.55))
        low = min(low, top - 0.10)
        creases = [
            (0.035, low),
            (0.004, max(0.40, low + 0.004)),
            (0, max(0.62, low + 0.004)),
            (0.004, max(0.735, low + 0.004)),
            (0.018, max(0.75, low + 0.004)),
        ]
        creases += [(0.020, max(top - 0.07, low + 0.004)), (0.030, top - 0.022), (0.055, top), (0.11, top + 0.002)]
        sections.append([(x, side * (HALF_WIDTH - inward), z) for inward, z in creases])
    return sections


def _front_wing(sections, side):
    """The same flank in front of the doors: it closes and drops towards the headlights."""
    bent = []
    for section in sections:
        bent.append(
            [(x, y - side * 0.10 * max(0, (x + 0.45) / 0.45) ** 2, z - (0.10 * max(0, (x + 0.9) / 0.9) ** 1.5 if z > 0.7 else 0)) for x, y, z in section]
        )
    return bent


def _flanks(parts, parent, m):
    rear, front = AXLES[1], AXLES[0]
    bed = np.r_[np.linspace(TAILGATE + 0.03, rear - 0.431, 14), np.linspace(rear - 0.43, rear + 0.43, 44), np.linspace(rear + 0.431, -3.20, 4)]
    doors = np.linspace(-3.17, -1.215, 40)
    wing = np.r_[[-1.205], np.linspace(front - 0.425, front + 0.43, 44), np.linspace(front + 0.431, -0.10, 10)]
    w = HALF_WIDTH
    for s in (-1, 1):
        parts.loft(_side_panel(bed, s, BED_TOP), m["white"], parent, "bed_side")
        parts.loft(_side_panel(doors, s, 0.965), m["white"], parent, "doors")
        parts.loft(_front_wing(_side_panel(wing, s, 0.96), s), m["white"], parent, "front_wing")
        x0, x1 = TAILGATE + 0.03, -3.20
        lining = [(x0, s * (w - 0.11), BED_TOP), (x1, s * (w - 0.11), BED_TOP), (x1, s * (w - 0.13), BED_FLOOR), (x0, s * (w - 0.13), BED_FLOOR)]
        parts.mesh("bed_lining", lining, [(0, 1, 2, 3)], m["bed"], parent, False)
        parts.box((rear - 0.44, rear + 0.44), (s * 0.52, s * 0.72), (BED_FLOOR, 0.74), m["bed"], parent, 0.06, "wheel_box")
        for x in np.linspace(-4.62, -3.36, 6):  # hooks for a tarpaulin
            hook = [(x - 0.03, w - 0.025, -0.045), (x - 0.03, w + 0.006, -0.050), (x + 0.03, w + 0.006, -0.050), (x + 0.03, w - 0.025, -0.045)]
            parts.tube([(a, s * b, BED_TOP + c) for a, b, c in hook], 0.006, m["chipped"], parent)
        parts.box((-3.10, -1.25), (s * (w - 0.05), s * (w - 0.005)), (0.285, 0.345), m["black"], parent, 0.012, "sill")
        parts.box((-3.205, -3.168), (s * 0.60, s * (w - 0.02)), (0.36, 0.96), m["seal"], parent)
        for x in (-2.19, -1.235):  # gaps of the doors
            parts.box((x - 0.004, x + 0.004), (s * (w - 0.03), s * (w + 0.0015)), (0.40, 0.96), m["seal"], parent)
        for x in (-2.02, -2.98):
            parts.box((x - 0.065, x + 0.065), (s * (w - 0.02), s * (w + 0.012)), (0.83, 0.862), m["black"], parent, 0.008, "door_handle")
        for x in AXLES:
            _wheel_arch(parts, parent, x, s, m)
    parts.box((TAILGATE + 0.03, -3.20), (-0.71, 0.71), (BED_FLOOR - 0.05, BED_FLOOR), m["bed"], parent, 0, "bed_floor")
    parts.box((-3.23, -3.19), (-w + 0.06, w - 0.06), (BED_FLOOR, BED_TOP), m["white"], parent, 0.01, "bulkhead")


def _wheel_arch(parts, parent, x, s, m):
    """Flared lip, mud flap and the dark inside of the arch."""
    w, z0 = HALF_WIDTH, WHEEL_CENTRE + 0.01
    lip = ((0.440, w - 0.05), (0.444, w + 0.012), (0.462, w + 0.020), (0.50, w + 0.010), (0.545, w - 0.006))
    angles = np.linspace(-0.06, math.pi + 0.06, 34)
    parts.loft([[(x + r * math.cos(a), s * y, z0 + r * math.sin(a)) for r, y in lip] for a in angles], m["white"], parent, "arch_lip")
    parts.box((x - 0.475, x - 0.455), (s * 0.60, s * 0.82), (-0.02, 0.27), m["black"], parent, 0.004, "mud_flap")
    inner = [(x + 0.45 * math.cos(a), s * 0.55, z0 + 0.45 * math.sin(a)) for a in np.linspace(0, math.pi, 16)]
    outer = [(a, s * (w - 0.03), z) for a, _, z in inner]
    faces = [(k, k + 1, k + 17, k + 16) for k in range(15)] + [(k, k + 1, 15) for k in range(14)]
    parts.mesh("arch", inner + outer, faces, m["black"], parent)


def _tailgate(parts, parent, m, picture):
    """The tailgate with its pressed panel, the black bead above it, the latches, the corner posts and the lamps."""
    w = TAILGATE_HALF
    if picture:
        skin, nt, b = new_material("tailgate")
        image = new_node(nt, "ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
        image.image = bpy.data.images.load(os.path.abspath(picture))
        nt.links.new(image.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.38
        b.inputs["Coat Weight"].default_value = 0.2
        b.inputs["Coat Roughness"].default_value = 0.2
    else:
        skin = m["white"]
    ys = np.linspace(-w, w, 61)
    zs = np.linspace(TAILGATE_BOTTOM, BED_TOP - 0.004, 43)

    def step(q, width):
        return 1 / (1 + np.exp(-np.clip(q / width, -40, 40)))

    vertices, uv = [], []
    for z in zs:
        for y in ys:
            pressed = step(0.70 - abs(y), 0.007) * step(0.825 - z, 0.006) * step(z - 0.535, 0.006)
            vertices.append((TAILGATE - 0.022 + 0.013 * pressed, y, z))
            uv.append(((w - y) / (2 * w), (z - TAILGATE_BOTTOM) / (BED_TOP - TAILGATE_BOTTOM)))
    faces = [(i * 61 + j, (i + 1) * 61 + j, (i + 1) * 61 + j + 1, i * 61 + j + 1) for i in range(42) for j in range(60)]
    parts.mesh("tailgate", vertices, faces, skin, parent, True, np.array([uv[k] for f in faces for k in f]))
    parts.box((TAILGATE - 0.006, TAILGATE + 0.035), (-w, w), (TAILGATE_BOTTOM, BED_TOP - 0.002), m["white"], parent, 0.006, "tailgate_inside")
    parts.box((TAILGATE - 0.026, TAILGATE + 0.045), (-0.745, 0.745), (BED_TOP - 0.012, BED_TOP + 0.012), m["black"], parent, 0.007, "bead")
    for k in range(3):
        x = TAILGATE - 0.012 + 0.018 * k
        parts.tube([(x, -0.735, BED_TOP + 0.012), (x, 0.735, BED_TOP + 0.012)], 0.0035, m["black"], parent)
    post = HALF_WIDTH
    for s in (-1, 1):
        at = (TAILGATE - 0.036, s * 0.665, BED_TOP - 0.040)
        parts.box((-0.014, 0.014), (-0.078, 0.078), (-0.013, 0.013), m["black"], parent, 0.010, "latch", at, (-0.05 * s, 0, 0))
        parts.box((TAILGATE - 0.032, TAILGATE - 0.015), (s * 0.60, s * 0.70), (BED_TOP - 0.062, BED_TOP - 0.052), m["bumper"], parent, 0.003)
        parts.box((TAILGATE - 0.012, TAILGATE + 0.10), (s * (w + 0.004), s * (post - 0.006)), (0.50, BED_TOP), m["white"], parent, 0.02, "corner_post")
        parts.box((TAILGATE - 0.02, TAILGATE + 0.06), (s * 0.74, s * 0.815), (BED_TOP - 0.006, BED_TOP + 0.022), m["chipped"], parent, 0.012, "corner")
        for z0, z1, lamp in ((0.745, 0.850, "amber_light"), (0.690, 0.743, "reflector"), (0.575, 0.688, "tail_light"), (0.515, 0.573, "reversing_light")):
            parts.box((TAILGATE - 0.034, TAILGATE + 0.075), (s * (w + 0.006), s * (post + 0.016)), (z0, z1), m[lamp], parent, 0.012, "lamp")
        for z in (0.800, 0.632):
            bulb = (TAILGATE - 0.0355, s * (w + 0.033), z)
            parts.box((-0.002, 0.002), (-0.018, 0.018), (-0.022, 0.022), m["bulb"], parent, 0.0018, "bulb", bulb)
    parts.box((TAILGATE, TAILGATE + 0.10), (-0.78, 0.78), (0.40, 0.505), m["white"], parent, 0.02, "cross_member")
    parts.box((TAILGATE - 0.10, TAILGATE - 0.02), (-0.52, 0.52), (0.30, 0.375), m["bumper"], parent, 0.012, "rear_step")
    for s in (-1, 1):
        parts.box((TAILGATE - 0.06, TAILGATE + 0.25), (s * 0.40 - 0.03, s * 0.40 + 0.03), (0.30, 0.36), m["black"], parent)
    parts.box((TAILGATE - 0.018, TAILGATE - 0.010), (-0.18, 0.18), (0.385, 0.495), m["white"], parent, 0.004, "number_plate")


def _cab(parts, parent, m):
    """Roof, pillars, windows, and the guard of flat bars that protects the rear window."""
    white, glass, w = m["white"], m["glass"], HALF_WIDTH
    across = np.linspace(-1, 1, 25)
    roof = ((-3.13, 0.655, 1.560, 0.055), (-3.08, 0.668, 1.592, 0.060), (-2.95, 0.675, 1.608, 0.066), (-2.3, 0.68, 1.612, 0.070))
    roof += ((-1.85, 0.675, 1.600, 0.062), (-1.72, 0.665, 1.575, 0.050), (-1.66, 0.655, 1.545, 0.045))
    parts.loft([[(x, half * q, z + bulge * (1 - abs(q) ** 2.6)) for q in across] for x, half, z, bulge in roof], white, parent, "roof")
    for s in (-1, 1):
        parts.loft([[(x, s * (w - 0.055), 0.955), (x, s * (w - 0.060), 0.975)] for x in (-3.17, -1.20)], white, parent, "belt")
        gutter = [(-3.12, 0.662, 1.572), (-2.95, 0.678, 1.602), (-2.3, 0.683, 1.606), (-1.86, 0.678, 1.596), (-1.68, 0.662, 1.555)]
        parts.tube([(x, s * y, z) for x, y, z in gutter], 0.018, white, parent)
        pillars = [((-3.17, 0.765, 0.965), (-3.11, 0.665, 1.575), 0.040), ((-2.19, 0.768, 0.965), (-2.20, 0.683, 1.60), 0.028)]
        pillars += [((-1.20, 0.765, 0.965), (-1.69, 0.665, 1.565), 0.026)]
        for a, b, r in pillars:
            parts.tube([(x, s * y, z) for x, y, z in (a, b)], r, white, parent)
        for x0, x1, x2, x3 in ((-3.11, -2.23, -2.24, -3.04), (-2.15, -1.30, -1.74, -2.16)):
            pane = [(x0, s * 0.762, 0.985), (x1, s * 0.762, 0.985), (x2, s * 0.676, 1.575), (x3, s * 0.676, 1.575)]
            parts.mesh("window", pane, [(0, 1, 2, 3)], glass, parent, False)
        parts.tube([(-1.32, s * 0.79, 1.03), (-1.27, s * 0.93, 1.05)], 0.012, m["black"], parent)
        parts.box((-1.30, -1.23), (s * 0.97 - 0.085, s * 0.97 + 0.085), (0.99, 1.16), m["black"], parent, 0.03, "mirror")
    parts.mesh(
        "rear_window", [(-3.172, -0.70, 1.03), (-3.172, 0.70, 1.03), (-3.125, 0.625, 1.545), (-3.125, -0.625, 1.545)], [(0, 1, 2, 3)], glass, parent, False
    )
    parts.box((-3.20, -3.14), (-0.77, 0.77), (0.90, 1.03), white, parent, 0.015, "window_sill")
    parts.tube([(-3.178, -0.70, 1.035), (-3.178, 0.70, 1.035), (-3.132, 0.625, 1.54), (-3.132, -0.625, 1.54)], 0.014, m["seal"], parent, True)
    parts.mesh("windscreen", [(-1.20, -0.745, 0.975), (-1.20, 0.745, 0.975), (-1.68, 0.645, 1.55), (-1.68, -0.645, 1.55)], [(0, 1, 2, 3)], glass, parent, False)
    parts.box((-3.236, -3.194), (-0.655, 0.655), (1.545, 1.592), m["chipped"], parent, 0.005, "guard_top")
    parts.box((-3.290, -3.250), (-0.735, 0.735), (0.930, 0.972), m["chipped"], parent, 0.005, "guard_foot")
    for y0, y1, z1, half in ((-0.725, -0.650, 1.575, 0.022), (0.725, 0.650, 1.575, 0.022), (-0.170, -0.165, 1.56, 0.015), (0.170, 0.165, 1.56, 0.015)):
        corners = ((-0.02, -half), (-0.02, half), (0.02, half), (0.02, -half))
        bar = [(x + dx, y + dy, z) for x, y, z in ((-3.27, y0, 0.95), (-3.215, y1, z1)) for dx, dy in corners]
        parts.mesh("guard_bar", bar, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m["chipped"], parent, False)


def _front(parts, parent, m):
    y = np.linspace(-0.76, 0.76, 21)
    bonnet = ((-1.19, 0.765, 0.945), (-0.9, 0.765, 0.925), (-0.45, 0.755, 0.89), (-0.12, 0.70, 0.835), (-0.05, 0.68, 0.79), (-0.045, 0.68, 0.70))
    parts.loft([[(x, q * half / 0.76, z + 0.035 * (1 - abs(q / 0.76) ** 3)) for q in y] for x, half, z in bonnet], m["white"], parent, "bonnet")
    parts.box((-0.07, -0.02), (-0.44, 0.44), (0.60, 0.72), m["black"], parent, 0.01, "grille")
    parts.box((-0.10, 0.03), (-0.78, 0.78), (0.36, 0.54), m["bumper"], parent, 0.035, "front_bumper")
    for s in (-1, 1):
        parts.box((-0.075, -0.012), (s * 0.47, s * 0.66), (0.60, 0.73), m["headlight"], parent, 0.012, "headlight")
    parts.box((-4.6, -0.15), (-0.50, 0.50), (0.28, 0.46), m["black"], parent, 0, "chassis")


def _wheel(parts, parent, x, s, m):
    r = WHEEL_RADIUS
    wheel = parts.empty("wheel", parent, (x, s * 0.72, r))
    tread = [(0.19, 0.09), (0.25, 0.108), (r - 0.03, 0.106), (r - 0.006, 0.085), (r, 0.06), (r, -0.06), (r - 0.03, -0.105), (0.20, -0.10)]
    parts.turned([(a, b * s) for a, b in tread], m["tyre"], wheel, 48, "tyre")
    dish = [(0.195, 0.085), (0.185, 0.06), (0.13, 0.045), (0.085, 0.05), (0.075, 0.09), (0.001, 0.095)]
    parts.turned([(a, b * s) for a, b in dish], m["rim"], wheel, 40, "rim")
    for k in range(8):
        t = k / 8 * 6.283
        at = (0.155 * math.cos(t), s * 0.056, 0.155 * math.sin(t))
        parts.box((-0.022, 0.022), (-0.004, 0.004), (-0.015, 0.015), m["black"], wheel, 0.003, "hole", at)
    return wheel


def pickup(scene, riders=None, tailgate=None):
    """Build the pick-up -> (parent object, [front right, front left, rear right, rear left wheels])."""
    parts = Parts(scene)
    parent = parts.empty("pickup")
    body = parts.empty("body", parent, (0, 0, LIFT))
    m = _materials(parts)
    _flanks(parts, body, m)
    _tailgate(parts, body, m, tailgate)
    _cab(parts, body, m)
    _front(parts, body, m)
    wheels = [_wheel(parts, parent, x, s, m) for x in AXLES for s in (-1, 1)]
    riders = RIDERS if riders is None else riders
    if riders:
        _seat_riders(parts, body, riders)
    return parent, wheels
