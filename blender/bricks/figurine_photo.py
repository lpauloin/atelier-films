"""figurine_photo.py: the real photo of the figurines taken on the island of Oléron, full frame and untouched; then the
camera pulls back, its colours spill out as bricks that settle into a carpet, and the bride and groom come out of it.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P figurine_photo.py -- scenario.json out/ i0 i1 W H samples [--redo]

Scenario keys:
    "photo"     file of the photo
    "colours"  54 rows of 96 "#rrggbb" colours sampled from the photo
    "duration"     duration
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]
from figurines import *
import colorsys

rnd = random.Random(6)
pl = plastic(roughness=0.22)
brights = plastic(roughness=0.23, glow=0.28)
T = S["duration"]
world(top="#E6F4FF", bottom="#5AA6EA", background="#3F8FE6", strength=0.62, horizon="#A9D6FA")
lamp((-60, -90, 90), (0, -20, 0), 30, 95000, "#FFF4E2")
lamp((80, -70, 50), (0, -20, 0), 40, 26000, "#CFE4FF")
W_, H_ = 48.0, 27.0
Z0 = 1.6
table = plate(48, 48, seg=12)
[make_object(table, pl, "#1467D8", (48 * i, 48 * j - 20, 0)) for i in range(-3, 4) for j in range(-3, 4)]
m = bpy.data.materials.new("photo")
m.use_nodes = True
nt = m.node_tree
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = bpy.data.images.load(S["photo"])
tx.interpolation = "Cubic"
e = nt.nodes.new("ShaderNodeEmission")
nt.links.new(tx.outputs[0], e.inputs[0])
nt.links.new(e.outputs[0], node(m, "OUTPUT_MATERIAL").inputs[0])
bm = bmesh.new()
uv = bm.loops.layers.uv.new()
f = bm.faces.new([bm.verts.new(p) for p in ((-W_ / 2, 0, Z0), (W_ / 2, 0, Z0), (W_ / 2, 0, Z0 + H_), (-W_ / 2, 0, Z0 + H_))])
for l, q in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
    l[uv].uv = q
me = bpy.data.meshes.new("photo")
bm.to_mesh(me)
me.materials.append(m)
o = bpy.data.objects.new("photo", me)
sc.collection.objects.link(o)
for i in range(13):
    [make_object(brick(4, 2, 1.2, True, seg=8), pl, RED if i % 2 else WHITE, (-24 + 4 * i, 0.6, z)) for z in (0.02, Z0 + H_ + 0.1)]
for k in range(24):
    [make_object(brick(2, 2, 1.2, k == 23, seg=8), pl, WHITE if k % 2 else RED, (s * (W_ / 2 + 1.05), 0.6, 1.2 * k + 0.6)) for s in (-1, 1)]
B = []
C = S["colours"]
vivid = []
for j in range(26, 47):  # the bold colours of the front row of figurines
    for i in range(8, 92):
        h, s, v = colorsys.rgb_to_hsv(*(int(C[j][i][k : k + 2], 16) / 255 for k in (1, 3, 5)))
        s > 0.55 and v > 0.62 and not 0.54 < h < 0.66 and vivid.append((i, j, C[j][i]))
rnd.shuffle(vivid)
CA = [(x, y) for y in range(-2, -36, -1) for x in range(-14, 14, 2)]
whites = [(x, y) for x, y in CA if abs(x) > 11]
for n, (x, y) in enumerate(CA):
    y = y - 0.5
    i, j, c = vivid[n % len(vivid)]
    h, s, v = colorsys.rgb_to_hsv(*(int(c[k : k + 2], 16) / 255 for k in (1, 3, 5)))
    c = "#%02x%02x%02x" % tuple(int(255 * q) for q in colorsys.hsv_to_rgb(h, min(1, s * 1.15), min(1, 0.25 + v * 0.85)))
    border = abs(x + 1) > 12
    o = make_object(brick(2, 1, 0.8, True, seg=10), brights, WHITE if border else c, (x + 1, y, 0.02))
    B.append(
        (
            o,
            Vector(((i / 96 - 0.5) * W_, -0.3, Z0 + H_ * (1 - j / 54))),
            Vector((x + 1, y, 0.02)),
            2.7 + 1.35 * (-y / 36) + 0.2 * rnd.random(),
            (rnd.uniform(-9, 9), rnd.uniform(-9, 9), rnd.uniform(-9, 9)),
            rnd.random(),
        )
    )
VO = [
    (
        make_object(brick(rnd.choice((1, 2)), 1, 0.8, True, seg=10), brights, rnd.choice(vivid)[2]),
        rnd.uniform(-20, 20),
        rnd.uniform(6, 18),
        rnd.choice((-1, 1)) * rnd.uniform(13, 27),
        rnd.uniform(-44, -18),
        rnd.uniform(8, 22),
        2.6 + 1.3 * rnd.random(),
        (rnd.uniform(-8, 8), rnd.uniform(-8, 8), 0),
    )
    for _ in range(110)
]
her, him = Figurine("her", "dress", False, None, (0, 0, 0), 1.05), Figurine("him", "summer", False, None, (0, 0, 0), 1.05)
D0 = W_ * 50 / 36
ZM = Z0 + H_ / 2


def update(t):
    for o, a, b_, q, r, h in B:
        u = (t - q) / 1.0
        hide(o, u <= 0)
        k = min(1, max(0, u))
        e = k * k * (3 - 2 * k)
        p = a.lerp(b_, e)
        p.z += (9 + 9 * h) * 4 * k * (1 - k) * 0.8
        o.location = p
        o.rotation_euler = tuple(v * (1 - k) ** 1.5 for v in r)
        o.scale = (min(1, 0.25 + 1.4 * k),) * 3
    for o, x0, z0, x1, y1, h, q, r in VO:
        u = (t - q) / 1.7
        hide(o, not 0 < u < 1.25)
        o.location = (x0 + (x1 - x0) * u, y1 * u, max(0.1, z0 + h * 4 * u * (1 - u) * 0.55 - z0 * u * u))
        o.rotation_euler = tuple(v * u for v in r)
        o.scale = (min(1, 0.2 + 2 * u),) * 3
    for f, x, q, c in ((him, -4.4, 4.7, -1), (her, 4.4, 5.2, 1)):
        u = min(1, max(0, (t - q) / 1.3))
        e = 1 - (1 - u) ** 1.6
        hide_figure(f, t < q)
        y = -0.8 - 19 * e
        f.o.location = (x * (0.6 + 0.4 * e), y, 0.85 + 4.72 + 4.5 * abs(math.sin(math.pi * 2 * e)) * (u < 1) + 3 * (1 - e))
        f.o.rotation_euler = (0, 0, rad(90 + (c * -14) * e))
        f.animate(t, "laugh" if u > 0.7 else "oh", 0.7 * c)
        f.o.scale = (1.05 * min(1, 0.3 + 1.6 * u),) * 3
        f.head(c * 6 * math.sin(t * 2))
        f.arm(-1, *((165, 24) if u < 1 else (150 if c > 0 else 20, 22 + 14 * math.sin(t * 9) if c > 0 else 6)))
        f.arm(1, *((165, 24) if u < 1 else (150 if c < 0 else 20, 22 + 14 * math.sin(t * 9) if c < 0 else 6)))
    p, c, f = path(
        [
            (0, (0, -D0, ZM), (0, 0, ZM), 50),
            (2.5, (0, -D0 * 0.985, ZM), (0, 0, ZM), 50),
            (5.4, (-8, -68, 20), (0, -12, 10.5), 44),
            (T, (4, -60, 17), (0, -14, 9.5), 44),
        ],
        t,
    )
    aim(p, c, f)
    cam.data.dof.use_dof = False


def hide_figure(f, v):
    for o in f.parts:
        hide(o, v)


render(update)
