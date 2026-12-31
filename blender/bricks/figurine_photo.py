"""figurine_photo.py: the real photo of the figurines taken on the island of Oléron, full frame and untouched; then the
camera pulls back, its colours spill out as bricks that settle into a carpet, and the bride and groom come out of it.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P figurine_photo.py -- scenario.json out/ i0 i1 W H samples [--refaire]

Scenario keys:
    "photo"     file of the photo
    "couleurs"  54 rows of 96 "#rrggbb" colours sampled from the photo
    "duree"     duration
"""

import sys, os

ICI = os.path.dirname(os.path.abspath(__file__))
BLA = ICI
sys.path[:0] = [ICI, BLA]
from figurines import *
import colorsys

rnd = random.Random(6)
pl = plastique(rug=0.22)
vifs = plastique(rug=0.23, lueur=0.28)
T = S["duree"]
monde(haut="#E6F4FF", bas="#5AA6EA", fond="#3F8FE6", force=0.62, horizon="#A9D6FA")
lampe((-60, -90, 90), (0, -20, 0), 30, 95000, "#FFF4E2")
lampe((80, -70, 50), (0, -20, 0), 40, 26000, "#CFE4FF")
W_, H_ = 48.0, 27.0
Z0 = 1.6
table = plaque(48, 48, seg=12)
[objet(table, pl, "#1467D8", (48 * i, 48 * j - 20, 0)) for i in range(-3, 4) for j in range(-3, 4)]
m = bpy.data.materials.new("photo")
m.use_nodes = True
nt = m.node_tree
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = bpy.data.images.load(S["photo"])
tx.interpolation = "Cubic"
e = nt.nodes.new("ShaderNodeEmission")
nt.links.new(tx.outputs[0], e.inputs[0])
nt.links.new(e.outputs[0], noeud(m, "OUTPUT_MATERIAL").inputs[0])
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
    [objet(brique(4, 2, 1.2, True, seg=8), pl, ROUGE if i % 2 else BLANC, (-24 + 4 * i, 0.6, z)) for z in (0.02, Z0 + H_ + 0.1)]
for k in range(24):
    [objet(brique(2, 2, 1.2, k == 23, seg=8), pl, BLANC if k % 2 else ROUGE, (s * (W_ / 2 + 1.05), 0.6, 1.2 * k + 0.6)) for s in (-1, 1)]
B = []
C = S["couleurs"]
vif = []
for j in range(26, 47):  # the bold colours of the front row of figurines
    for i in range(8, 92):
        h, s, v = colorsys.rgb_to_hsv(*(int(C[j][i][k : k + 2], 16) / 255 for k in (1, 3, 5)))
        s > 0.55 and v > 0.62 and not 0.54 < h < 0.66 and vif.append((i, j, C[j][i]))
rnd.shuffle(vif)
CA = [(x, y) for y in range(-2, -36, -1) for x in range(-14, 14, 2)]
blancs = [(x, y) for x, y in CA if abs(x) > 11]
for n, (x, y) in enumerate(CA):
    y = y - 0.5
    i, j, c = vif[n % len(vif)]
    h, s, v = colorsys.rgb_to_hsv(*(int(c[k : k + 2], 16) / 255 for k in (1, 3, 5)))
    c = "#%02x%02x%02x" % tuple(int(255 * q) for q in colorsys.hsv_to_rgb(h, min(1, s * 1.15), min(1, 0.25 + v * 0.85)))
    bord = abs(x + 1) > 12
    o = objet(brique(2, 1, 0.8, True, seg=10), vifs, BLANC if bord else c, (x + 1, y, 0.02))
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
        objet(brique(rnd.choice((1, 2)), 1, 0.8, True, seg=10), vifs, rnd.choice(vif)[2]),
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
elle, lui = Figurine("elle", "robe", False, None, (0, 0, 0), 1.05), Figurine("lui", "ete", False, None, (0, 0, 0), 1.05)
D0 = W_ * 50 / 36
ZM = Z0 + H_ / 2


def maj(t):
    for o, a, b_, q, r, h in B:
        u = (t - q) / 1.0
        cache(o, u <= 0)
        k = min(1, max(0, u))
        e = k * k * (3 - 2 * k)
        p = a.lerp(b_, e)
        p.z += (9 + 9 * h) * 4 * k * (1 - k) * 0.8
        o.location = p
        o.rotation_euler = tuple(v * (1 - k) ** 1.5 for v in r)
        o.scale = (min(1, 0.25 + 1.4 * k),) * 3
    for o, x0, z0, x1, y1, h, q, r in VO:
        u = (t - q) / 1.7
        cache(o, not 0 < u < 1.25)
        o.location = (x0 + (x1 - x0) * u, y1 * u, max(0.1, z0 + h * 4 * u * (1 - u) * 0.55 - z0 * u * u))
        o.rotation_euler = tuple(v * u for v in r)
        o.scale = (min(1, 0.2 + 2 * u),) * 3
    for f, x, q, c in ((lui, -4.4, 4.7, -1), (elle, 4.4, 5.2, 1)):
        u = min(1, max(0, (t - q) / 1.3))
        e = 1 - (1 - u) ** 1.6
        cache_f(f, t < q)
        y = -0.8 - 19 * e
        f.o.location = (x * (0.6 + 0.4 * e), y, 0.85 + 4.72 + 4.5 * abs(math.sin(math.pi * 2 * e)) * (u < 1) + 3 * (1 - e))
        f.o.rotation_euler = (0, 0, rad(90 + (c * -14) * e))
        f.vie(t, "rire" if u > 0.7 else "oh", 0.7 * c)
        f.o.scale = (1.05 * min(1, 0.3 + 1.6 * u),) * 3
        f.tete(c * 6 * math.sin(t * 2))
        f.bras(-1, *((165, 24) if u < 1 else (150 if c > 0 else 20, 22 + 14 * math.sin(t * 9) if c > 0 else 6)))
        f.bras(1, *((165, 24) if u < 1 else (150 if c < 0 else 20, 22 + 14 * math.sin(t * 9) if c < 0 else 6)))
    p, c, f = chemin(
        [
            (0, (0, -D0, ZM), (0, 0, ZM), 50),
            (2.5, (0, -D0 * 0.985, ZM), (0, 0, ZM), 50),
            (5.4, (-8, -68, 20), (0, -12, 10.5), 44),
            (T, (4, -60, 17), (0, -14, 9.5), 44),
        ],
        t,
    )
    vise(p, c, f)
    cam.data.dof.use_dof = False


def cache_f(f, v):
    for o in f.parts:
        cache(o, v)


rendre(maj)
