"""passengers.py: the people on board, as believable silhouettes: places, postures, clothes, never somebody's portrait.

Imported by ferry.py, small_boat.py and pickup.py. Metres, z up.

    Crowd(parts)                         skins, clothes, hair and hats to draw from, for a crowd seen from afar
    bystander(parts, parent, …)          a light figure, seated or standing: a deck, a bench
    rider(parts, parent, pose, looks)    a figure built joint by joint, seen from a few metres: the bed of a pick-up

Volumes are rounded cones merged by remeshing: cloth, skin and hair have no seam.
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from mathutils import Matrix, Vector

UPPER_ARM, FOREARM, THIGH, SHIN = 0.31, 0.29, 0.45, 0.45  # a limb never stretches beyond these lengths
SHOULDER_TURN, NECK_TURN = math.radians(24), math.radians(40)  # how far the shoulders, then the head, turn from the hips


def _volume(parts, parent, name, limbs, material, voxel, smoothing, segments=12, rounds=2, joint=1.0, folds=0.0):
    """One merged volume from limbs = [(from, to, radius at the start, radius at the end), …]; folds: depth of the creases of a cloth."""
    import bmesh

    bm = bmesh.new()
    for a, b, ra, rb in limbs:
        a, b = (Vector([float(q) for q in p]) for p in (a, b))
        along = b - a
        if along.length > 1e-3:
            place = Matrix.Translation((a + b) / 2) @ along.to_track_quat("Z", "Y").to_matrix().to_4x4()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=ra, radius2=rb, depth=along.length, matrix=place)
        for p, r in ((a, ra), (b, rb)):
            bmesh.ops.create_icosphere(bm, subdivisions=rounds, radius=r * joint, matrix=Matrix.Translation(p))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material)
    o = parts.link(bpy.data.objects.new(name, me), parent)
    k = o.modifiers.new("remesh", "REMESH")
    k.mode = "VOXEL"
    k.voxel_size = voxel
    k.use_smooth_shade = True
    o.modifiers.new("smooth", "SMOOTH").iterations = smoothing
    if folds:
        creases = bpy.data.textures.new("folds", "CLOUDS")
        creases.noise_scale = 0.055
        creases.noise_depth = 2
        d = o.modifiers.new("folds", "DISPLACE")
        d.texture = creases
        d.strength = folds
        d.mid_level = 0.5
        d.texture_coords = "LOCAL"
    return o


# ---- seen from afar
SKINS = ((0.52, 0.30, 0.20), (0.40, 0.21, 0.13), (0.26, 0.13, 0.075), (0.60, 0.37, 0.26))
TOPS = (
    (0.02, 0.02, 0.025),
    (0.60, 0.05, 0.09),
    (0.55, 0.56, 0.55),
    (0.02, 0.22, 0.26),
    (0.70, 0.17, 0.14),
    (0.05, 0.07, 0.16),
    (0.62, 0.55, 0.42),
    (0.10, 0.04, 0.16),
)
BOTTOMS = ((0.03, 0.04, 0.07), (0.28, 0.25, 0.18), (0.02, 0.02, 0.02), (0.05, 0.09, 0.20), (0.30, 0.32, 0.30))
HAIRS = ((0.02, 0.012, 0.008), (0.07, 0.03, 0.015), (0.16, 0.08, 0.035))
HATS = ((0.55, 0.40, 0.20), (0.45, 0.42, 0.34))
LIFE_JACKET = (0.62, 0.11, 0.025)


class Crowd:
    """The wardrobe of a crowd: `dress(rng)` draws (skin, top, bottom, hair)."""

    def __init__(self, parts):
        def cloth(name, colour, roughness=0.75):
            return parts.paint(name, colour, roughness, dirt=0.12)

        self.skins = [cloth(f"skin{i}", c, 0.55) for i, c in enumerate(SKINS)]
        self.tops = [cloth(f"top{i}", c) for i, c in enumerate(TOPS)]
        self.bottoms = [cloth(f"bottom{i}", c) for i, c in enumerate(BOTTOMS)]
        self.hairs = [cloth(f"hair{i}", c) for i, c in enumerate(HAIRS)]
        self.hats = [cloth(f"hat{i}", c) for i, c in enumerate(HATS)]
        self.life_jacket = cloth("life_jacket", LIFE_JACKET, 0.65)

    def dress(self, rng):
        return tuple(wardrobe[rng.integers(len(wardrobe))] for wardrobe in (self.skins, self.tops, self.bottoms, self.hairs))


def bystander(parts, parent, at, heading, clothes, seated=True, jacket=None, hat=None, seed=0):
    """A light figure. at: the point of the seat, or of the ground between the feet; heading in radians; clothes: Crowd.dress();
    jacket, hat: materials of a life jacket and of a straw hat, or None."""
    rng = np.random.default_rng(seed)
    body = parts.empty("passenger", parent, at, (0, 0, heading))
    skin, top, bottom, hair = clothes
    hips = 0.0 if seated else 0.84
    sway = rng.uniform(-0.06, 0.06)
    neck = hips + 0.55

    def volume(name, limbs, material, voxel=0.022):
        _volume(parts, body, name, limbs, material, voxel, 3)

    if seated:
        volume("thighs", [((0, 0.09, 0.07), (0.42, 0.11, 0.10), 0.085, 0.065), ((0, -0.09, 0.07), (0.42, -0.11, 0.10), 0.085, 0.065)], bottom)
        shins = [((0.42, 0.11, 0.10), (0.46, 0.11, -0.36), 0.055, 0.042), ((0.42, -0.11, 0.10), (0.44, -0.11, -0.36), 0.055, 0.042)]
        feet = [((0.46, 0.11, -0.38), (0.60, 0.12, -0.40), 0.04, 0.035), ((0.44, -0.11, -0.38), (0.58, -0.12, -0.40), 0.04, 0.035)]
    else:
        volume("thighs", [((0, 0.09, 0.86), (0.02, 0.10, 0.46), 0.09, 0.06), ((0, -0.09, 0.86), (-0.02, -0.10, 0.46), 0.09, 0.06)], bottom)
        shins = [((0.02, 0.10, 0.46), (0, 0.10, 0.08), 0.052, 0.040), ((-0.02, -0.10, 0.46), (-0.03, -0.10, 0.08), 0.052, 0.040)]
        feet = [((0, 0.10, 0.05), (0.14, 0.11, 0.03), 0.04, 0.035), ((-0.03, -0.10, 0.05), (0.11, -0.11, 0.03), 0.04, 0.035)]
    volume("legs", shins + feet, skin)
    trunk = [((0, 0, hips + 0.08), (-0.02, 0, hips + 0.30), 0.135, 0.125), ((-0.02, 0, hips + 0.30), (-0.02, 0, neck - 0.08), 0.13, 0.145)]
    volume("trunk", trunk + [((-0.02, 0.13, neck - 0.05), (-0.02, -0.13, neck - 0.05), 0.07, 0.07)], top)
    if jacket:
        vest = [((0.01, 0, hips + 0.16), (0, 0, neck - 0.07), 0.168, 0.178), ((-0.02, 0.10, neck - 0.02), (-0.02, -0.10, neck - 0.02), 0.075, 0.075)]
        volume("life_jacket", vest, jacket, 0.026)
    arms = [
        ((-0.02, 0.19, neck - 0.06), (0.06 + sway, 0.24, hips + 0.27), 0.045, 0.037),
        ((0.06 + sway, 0.24, hips + 0.27), (0.27, 0.13, hips + 0.20), 0.036, 0.028),
        ((-0.02, -0.19, neck - 0.06), (0.05 - sway, -0.24, hips + 0.27), 0.045, 0.037),
        ((0.05 - sway, -0.24, hips + 0.27), (0.26, -0.12, hips + 0.19), 0.036, 0.028),
    ]
    head = [((-0.02, 0, neck - 0.02), (0, 0, neck + 0.09), 0.05, 0.048), ((0, 0, neck + 0.095), (0.015, 0, neck + 0.18), 0.082, 0.095)]
    volume("skin", arms + head, skin, 0.016)
    long_hair = [((-0.06, 0, neck + 0.15), (-0.07, 0, neck - 0.03), 0.065, 0.04)] if rng.random() < 0.5 else []
    volume("hair", [((-0.03, 0, neck + 0.165), (-0.02, 0, neck + 0.222), 0.098, 0.092)] + long_hair, hair, 0.018)
    if hat:
        brim = [(0.20, 0.222), (0.19, 0.230), (0.105, 0.245), (0.098, 0.31), (0.07, 0.345), (0.001, 0.34)]
        parts.turned([(r, neck + z) for r, z in brim], hat, body, 24, "hat", "z")
    return body


# ---- seen from a few metres
def _unit(v):
    return v / np.linalg.norm(v)


def _reach(start, end, longest):
    """`end`, brought closer when the limb would have to stretch."""
    d = end - start
    return start + d * min(1, longest / max(np.linalg.norm(d), 1e-4))


def _elbow(shoulder, hand, towards, arm=0.275):
    """Where the elbow falls between a shoulder and a hand, bent towards a point."""
    d = hand - shoulder
    n = np.linalg.norm(d)
    along = d / max(n, 1e-5)
    bend = math.sqrt(max(arm * arm - (n / 2) ** 2, 0.0004))
    q = towards - shoulder
    q = q - along * (q @ along)
    return shoulder + d / 2 + bend * q / max(np.linalg.norm(q), 1e-5)


def _curls(parts, parent, locks, material, rng):
    """Long curly hair: locks in spirals. locks = [(from, to, sideways curve), …]"""
    for a, b, side in locks:
        t = np.linspace(0, 1, 14)
        p = np.asarray(a)[None] * (1 - t)[:, None] + np.asarray(b)[None] * t[:, None]
        width = rng.uniform(0.008, 0.017) * (0.3 + t)
        phase = rng.uniform(0, 6)
        turns = rng.uniform(1.6, 2.8)
        p[:, 0] += width * np.cos(phase + t * turns * 6.28) + 0.03 * np.sin(t * 3.1) * side
        p[:, 1] += width * np.sin(phase + t * turns * 6.28)
        parts.tube([tuple(q) for q in p], rng.uniform(0.004, 0.008), material, parent, name="lock")


def rider(parts, parent, pose, materials, rng):
    """A figure from its joints.

    pose: "hips", "neck" (points), "heading" of the hips (radians), "look" (direction of the face: shoulders and head follow as
    far as a body can), "hands" {1: left, -1: right}, "legs" {1: (knee, ankle), -1: …}; clothes: "sleeve" (share of the upper
    arm, 0 = bare), "trousers" (share of the leg: 1 = to the knee, 2 = to the ankle), "hair": "short", "bun", "tail" or "curls",
    "beard", "shoulders" (half width). materials: "skin", "top", "bottom", "hair". rng: the chance behind the curls."""
    body = parts.empty("rider", parent)
    hips, neck = (np.array(pose[k], float) for k in ("hips", "neck"))
    up = _unit(neck - hips)
    ahead = np.array([math.cos(pose["heading"]), math.sin(pose["heading"]), 0])
    hip_left = _unit(np.cross(up, ahead))
    hip_ahead = np.cross(hip_left, up)
    half = pose.get("shoulders", 0.165)
    # a head turns as heads do: the shoulders follow by 24 degrees at most, the head by 40 more
    look = _unit(np.array(pose["look"], float))
    wanted = (math.atan2(look[1], look[0]) - pose["heading"] + math.pi) % (2 * math.pi) - math.pi
    twist = float(np.clip(wanted * 0.38, -SHOULDER_TURN, SHOULDER_TURN))
    turn = pose["heading"] + twist + float(np.clip(wanted - twist, -NECK_TURN, NECK_TURN))
    level = math.hypot(look[0], look[1])
    face = _unit(np.array([level * math.cos(turn), level * math.sin(turn), float(np.clip(look[2], -0.2, 0.25))]))
    ahead = hip_ahead * math.cos(twist) + np.cross(up, hip_ahead) * math.sin(twist)
    left = _unit(np.cross(up, ahead))

    skin, top, bottom = [], [], []
    sleeve, trousers = pose.get("sleeve", 0.5), pose.get("trousers", 1.0)
    for s in (1, -1):
        shoulder = neck + left * s * half - up * 0.055
        hand = np.array(pose["hands"][s], float)
        elbow = _reach(shoulder, _elbow(shoulder, hand, hips - up * 0.1 - ahead * 0.2), UPPER_ARM)
        hand = _reach(elbow, hand, FOREARM)
        palm = (hand - elbow) / max(np.linalg.norm(hand - elbow), 1e-4) * 0.085
        skin += [(shoulder, elbow, 0.046, 0.037), (elbow, hand, 0.038, 0.025), (hand, hand + palm, 0.032, 0.020)]
        if sleeve:
            top.append((shoulder, shoulder + (elbow - shoulder) * sleeve, 0.060, 0.058 + 0.006 * sleeve))
        hip = hips + hip_left * 0.09 * s
        knee, ankle = (np.array(p, float) for p in pose["legs"][s])
        knee = _reach(hip, knee, THIGH)
        ankle = _reach(knee, ankle, SHIN)
        toe = ankle + hip_ahead * 0.15 - np.array([0, 0, 0.03])
        skin += [(hip, knee, 0.078, 0.055), (knee, ankle, 0.054, 0.036), (ankle, toe, 0.038, 0.028)]
        bottom.append((hip, hip + (knee - hip) * min(trousers, 1.0), 0.094, 0.094 - 0.022 * min(trousers, 1)))
        if trousers > 1:
            bottom.append((knee, knee + (ankle - knee) * (trousers - 1), 0.070, 0.052))
    waist, chest = hips + up * 0.20, hips + up * 0.38
    top += [
        (hips + hip_left * 0.055 + up * 0.05, hips - hip_left * 0.055 + up * 0.05, 0.115, 0.115),
        (hips + up * 0.05, waist, 0.118, 0.108),
        (waist + left * 0.04, waist - left * 0.04, 0.103, 0.103),
        (waist, chest, 0.110, 0.118),
        (chest + left * 0.045, chest - left * 0.045, 0.112, 0.112),
        (chest + left * 0.05, neck - up * 0.07 + left * 0.07, 0.105, 0.072),
        (chest - left * 0.05, neck - up * 0.07 - left * 0.07, 0.105, 0.072),
        (neck + left * (half - 0.05) - up * 0.065, neck - left * (half - 0.05) - up * 0.065, 0.064, 0.064),
        (chest, neck - up * 0.08, 0.115, 0.085),
    ]
    if sleeve:
        top += [(neck + left * s * half * 0.80 - up * 0.046, neck - up * 0.006 + left * s * 0.022, 0.056, 0.060) for s in (1, -1)]
    bottom.append((hips + hip_left * 0.07, hips - hip_left * 0.07, 0.118, 0.118))

    head = neck + np.array([0, 0, 0.108]) + up * 0.03 + face * 0.040
    crown = up * 0.6 + np.array([0, 0, 0.5])
    crown = _unit(crown - face * (face @ crown))
    ear = np.cross(crown, face)
    skin += [
        (neck - up * 0.07, head - crown * 0.04, 0.064, 0.057),
        (head + crown * 0.030 - face * 0.018, head + crown * 0.030 + face * 0.004, 0.090, 0.082),
        (head - crown * 0.045 + face * 0.022, head - crown * 0.078 + face * 0.042, 0.058, 0.036),
        (head - crown * 0.005 + face * 0.083, head - crown * 0.030 + face * 0.098, 0.009, 0.013),
        (head + crown * 0.018 + face * 0.070 - ear * 0.03, head + crown * 0.018 + face * 0.070 + ear * 0.03, 0.021, 0.021),
    ]
    skin += [(head - crown * 0.01 + ear * s * 0.083 - face * 0.01, head + crown * 0.018 + ear * s * 0.086 - face * 0.015, 0.014, 0.016) for s in (1, -1)]
    skin += [(neck + left * s * half * 0.78 - up * 0.048, neck + up * 0.012 + left * s * 0.015, 0.050, 0.058) for s in (1, -1)]

    def volume(name, limbs, material, voxel, folds=0.0):
        _volume(parts, body, name, limbs, material, voxel, 9 if folds else 4, 16, 3, 0.995, folds)

    volume("skin", skin, materials["skin"], 0.011)
    volume("top", top, materials["top"], 0.013, 0.012)
    volume("bottom", bottom, materials["bottom"], 0.013, 0.010)
    style = pose.get("hair", "short")
    hair = [
        (head + crown * 0.050 - face * 0.030, head + crown * 0.046 - face * 0.012, 0.096, 0.090),
        (head + crown * 0.012 - face * 0.050, head - crown * 0.03 - face * 0.046, 0.082, 0.060),
        (head + crown * 0.088 + face * 0.025 - ear * 0.025, head + crown * 0.088 + face * 0.025 + ear * 0.025, 0.045, 0.045),
    ]
    if style == "bun":
        hair.append((head + crown * 0.015 - face * 0.125, head + crown * 0.035 - face * 0.135, 0.042, 0.040))
    if style == "tail":
        hair.append((head + crown * 0.03 - face * 0.11, head - crown * 0.16 - face * 0.12, 0.034, 0.018))
    if style == "curls":
        hair.append((head - crown * 0.02 - face * 0.055, head - crown * 0.20 - face * 0.085, 0.088, 0.075))
        for s in (1, -1):
            hair.append((head + ear * s * 0.075 - face * 0.01 + crown * 0.03, head + ear * s * 0.085 - crown * 0.11 - face * 0.02, 0.030, 0.030))
    volume("hair", hair, materials["hair"], 0.011, 0.022 if style in ("short", "curls") else 0.010)
    if style == "curls":
        locks = []
        for _ in range(150):
            a = head + crown * rng.uniform(-0.02, 0.09) - face * rng.uniform(0.03, 0.10) + ear * rng.uniform(-0.09, 0.09)
            b = head - crown * rng.uniform(0.24, 0.40) - face * rng.uniform(0.05, 0.14) + ear * rng.uniform(-0.14, 0.14)
            locks.append((a, b, rng.uniform(-1, 1)))
        _curls(parts, body, locks, materials["hair"], rng)
    if pose.get("beard"):
        beard = [(head - crown * 0.060 + face * 0.040 - ear * 0.03, head - crown * 0.060 + face * 0.040 + ear * 0.03, 0.050, 0.050)]
        beard += [(head - crown * 0.02 + ear * s * 0.07, head - crown * 0.05 + ear * s * 0.045 + face * 0.03, 0.022, 0.030) for s in (1, -1)]
        volume("beard", beard, materials["hair"], 0.009, 0.006)
    return body
