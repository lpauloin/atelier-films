"""brick_lanterns.py: lanterns made of translucent bricks, at their exact place in the photo; they light up softly one after another, then everything becomes real.
Usage: blender -b -P brick_lanterns.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {photo, lanterns: [(u, v, radius/width, color)], bulbs: [(u, v)], duration, light_up (lighting-up time), sharp (start of the change to the photo)}. The photo replaces the night background behind the lanterns."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../bricks")
from brick_toolbox import *

NX = 100.0
f = 50.0
D = NX / 36 * f
T = S["duration"]
fo = world(top="#3C6FC4", bottom="#0A1F55", background="#061638", strength=0.32)
lamp((-20, -90, 60), (0, 0, 0), 60, 14000, "#6FA8FF")
R0 = 4.6
bo = ball(R0)
L, A = [], []
rnd = random.Random(6)


def tr(colour, photo):
    m = plastic(photo, roughness=0.16, glow=0.001 + len(L) * 1e-6)
    b = node(m, "BSDF_PRINCIPLED")
    b.inputs["Transmission Weight"].default_value = 0.25
    b.inputs["IOR"].default_value = 1.35
    return m, b.inputs["Emission Strength"]


for n, (u, v, r, c) in enumerate(S["lanterns"]):
    y = (n % 3) * 5.0 - 4 if r < 0.05 else -6.0
    k = (D + y) / D
    x, z = (u - 0.5) * NX * k, (0.5 - v) * NX * 9 / 16 * k
    s = r * NX * k / R0
    m, e = tr(c, S["photo"])
    o = make_object(bo, m, c, (x, y, z))
    o.scale = (s, s, s)
    l = bpy.data.lights.new("p", "POINT")
    l.color = lin(c)
    l.shadow_soft_size = 2.0
    lo = bpy.data.objects.new("p", l)
    lo.location = (x, y - s * R0 - 1.5, z)
    sc.collection.objects.link(lo)
    L.append((o, e, l, lin(c), u, v, rnd.uniform(-0.12, 0.12), rnd.random() * 6, (x, y, z), s))
b = bmesh.new()
bmesh.ops.create_uvsphere(b, u_segments=16, v_segments=10, radius=0.62)
am = finish(b, "bulb")
for n, (u, v) in enumerate(S["bulbs"]):
    m = plastic(S["photo"], roughness=0.2, glow=0.002 + n * 1e-6)
    A.append((make_object(am, m, "#FFE9BF", ((u - 0.5) * NX, 0, (0.5 - v) * NX * 9 / 16)), node(m, "BSDF_PRINCIPLED").inputs["Emission Strength"], u))
    make_object(brick(0.8, 0.8, 0.8, False), plastic(S["photo"]), NIGHT, ((u - 0.5) * NX, 0, (0.5 - v) * NX * 9 / 16 + 0.4))
    A[-1] += (sc.collection.objects[-1],)
ny = 56
me = brick(1, 1, 0.5, seg=10)
F = []
for j in range(ny + 10):  # studded night wall, which will become the photo
    for i in range(int(NX) + 16):
        c = rnd.choice(["#0A2560", "#0B2A6B", "#0C2F78"])
        F.append(
            (
                make_object(me, plastic(S["photo"], roughness=0.35), c, ((i - 57.5) * 1.12, 14, (j - 32.5) * 1.12), rot=(math.pi / 2, 0, 0)),
                lin(c),
                i / 116,
                j / 66,
            )
        )
K = [(0, (-20, -D * 0.52, -9), (-10, 0, 6), 34), (S["sharp"] - 0.15, (0, -D, 0.0), (0, 0, 0), f)]


def update(t):
    aim(*path(K, t))
    sharp = lambda u, v: smooth((t - S["sharp"] - (0.7 * abs(u - 0.5) * 2 + 0.3 * (1 - v)) * (T - S["sharp"] - 0.85)) / 0.7)
    for n, (o, e, l, c, u, v, w, ph, p, s) in enumerate(L):
        a = smooth((t - 0.3 - (S["light_up"] - 0.9) * n / len(L)) / 0.9)
        e.default_value = 0.02 + 1.15 * a
        l.energy = 700 * a * (s**1.2)
        g = sharp(u, 1 - v)
        o.color = (*c, 1 - g)
        o.rotation_euler = (0, w + 0.05 * math.sin(t * 1.1 + ph) * (1 - g), ph)
        if n > len(L):
            pass
    for o, e, u, d in A:
        a = smooth((t - 0.8 - 1.8 * u) / 1.0)
        e.default_value = 0.05 + 7.0 * a
        g = sharp(u, 0.7)
        o.color = (*lin("#FFE9BF"), 1 - g)
        d.color = (*lin(NIGHT), 1 - g)
    for o, c, u, v in F:
        o.color = (*c, 1 - sharp(u, v))


render(update)
