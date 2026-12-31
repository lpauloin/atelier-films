"""speech_objects.py: THE VOWS. The picture of the speech stays large and sharp in a frame of bricks; beside it and in front,
each thing that is said is traced by the red thread, then built in bricks; the two figurines listen and react.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P speech_objects.py -- scenario.json out/ i0 i1 W H samples [--redo]

Scenario keys:
    "duration"    duration
    "video"    file name pattern of the frames of the speech (a % pattern filled with the frame number); "nv": how many there are
    "objects"   [{"form", "p", "rz", "scale", "t", "du", "contour", "effect": null | "take_off" | "floating", "t2"}, ...]: each
               thing said (shape from brick_objects_more.py, position, rotation, scale, time, duration, outline, effect: takes off | floats)
    "cam"      camera keys
    "mood"   [(t, her expression, his expression), ...]
    "place"    [[x, y] of her, [x, y] of him]
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]
from figurines import *
from brick_objects_more import FORMS

rnd = random.Random(8)
pl = plastic(roughness=0.22)
T = S["duration"]
world(top="#7FA9EE", bottom="#2A58B8", background="#0C2C84", strength=0.62, horizon="#2C62D2")
lamp((-50, -80, 70), (10, 0, 12), 34, 62000, "#FFF1DC")
lamp((80, -50, 40), (20, 0, 10), 36, 24000, "#BBD8FF")
table = plate(48, 48, seg=10)
[make_object(table, pl, "#1258C4", (48 * i, 48 * j, 0)) for i in range(-3, 5) for j in range(-3, 4)]
W_, H_, Z0 = 48.0, 27.0, 7.0
m = bpy.data.materials.new("video")
m.use_nodes = True
nt = m.node_tree
tx = nt.nodes.new("ShaderNodeTexImage")
tx.interpolation = "Cubic"
e = nt.nodes.new("ShaderNodeEmission")
nt.links.new(tx.outputs[0], e.inputs[0])
nt.links.new(e.outputs[0], node(m, "OUTPUT_MATERIAL").inputs[0])
bm = bmesh.new()
uv = bm.loops.layers.uv.new()
f = bm.faces.new([bm.verts.new(p) for p in ((-W_ / 2, 0, Z0), (W_ / 2, 0, Z0), (W_ / 2, 0, Z0 + H_), (-W_ / 2, 0, Z0 + H_))])
for l, q in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
    l[uv].uv = q
me = bpy.data.meshes.new("screen")
bm.to_mesh(me)
me.materials.append(m)
sc.collection.objects.link(bpy.data.objects.new("screen", me))
for i in range(13):
    [make_object(brick(4, 2, 1.2, True, seg=8), pl, WHITE if i % 2 else SKY, (-24 + 4 * i, 0.8, z)) for z in (Z0 - 1.2, Z0 + H_)]
for k in range(23):
    [make_object(brick(2, 2, 1.2, k == 22, seg=8), pl, SKY if k % 2 else WHITE, (s * 25.05, 0.8, Z0 + 1.2 * k)) for s in (-1, 1)]
for k in range(5):
    for i in range(14):
        make_object(brick(4, 6, 1.2, False), pl, ("#0F55B8", BLUE, "#2B7BE4")[(i * 3 + k) % 3], (-26 + 4 * i, 2.6, 1.2 * k))
OB = []
for d in S["objects"]:
    e = empty(d["p"])
    e.rotation_euler = (0, 0, d["rz"])
    e.scale = (d["scale"],) * 3
    C = FORMS[d["form"]]()
    V = voxels(C)
    km = max(v[2] for v in V) + 1
    ym = min(v[1] for v in V)
    P = []
    R = random.Random(3)
    for x, y, k, w, l, c, te in V:
        o = make_object(brick(w, l, 0.4, te, seg=8), plastic(roughness=0.08, clear=0.25) if c == "#3FA9F5" else pl, c)
        o.parent = e
        P.append(
            (
                o,
                Vector((x, y, k * 0.4)),
                k / km * 0.84 + 0.16 * R.random(),
                Vector((R.uniform(-5, 5) + (22 if d["form"] == "plane" else 0), R.uniform(-16, -3), R.uniform(1, 9))),
            )
        )
    F = [Thread([(x, ym - 0.9, z) for x, z in c], 0.30 / d["scale"] * 0.55, glow=0.6) for c in d["contour"]]
    [setattr(f.o, "parent", e) for f in F]
    OB.append((e, P, F, d))
her, him = Figurine("her", "dress", False, None, (0, 0, 0), 0.92), Figurine("him", "suit", False, None, (0, 0, 0), 0.92)
FE, FL = S["place"]


def update(t):
    im = bpy.data.images.load(S["video"] % min(int(t * FPS * (30 / FPS) + 0.5), S["nv"] - 1))
    old = tx.image
    tx.image = im
    old and bpy.data.images.remove(old)
    for e, P, F, d in OB:
        t0, du = d["t"], d["du"]
        u = (t - t0) / 1.0
        v = (t - t0 - 0.9 - du) / 0.8
        for n, f in enumerate(F):
            f.trace(smooth(v), smooth(u))
        for o, p, q, dd in P:
            u = (t - t0 - 0.7 - q * (du - 0.45)) / 0.45
            hide(o, u <= 0)
            k = settle(u) if u < 1 else 0
            o.location = p + dd * k
            o.rotation_euler = (2 * k, -1.6 * k, k) if 0 < u < 0.82 else (0, 0, 0)
        b = Vector(d["p"])
        ef = d.get("effect")
        a = max(0, t - (d.get("t2") or 1e9))
        if ef == "take_off":
            e.location = b + Vector((10 * a * a + 3 * a, -2 * a, 7 * max(0, a - 0.3) ** 1.8 + 0.25 * math.sin(t * 3) * (a > 0)))
            e.rotation_euler = (0, -0.30 * smooth(a / 0.9), d["rz"])
        elif ef == "floating":
            e.location = b + Vector((0.5 * math.sin(t * 0.9 + b.x), 0, 0.35 * math.sin(t * 2.1 + b.x)))
            e.rotation_euler = (0.05 * math.sin(t * 1.7), 0.07 * math.sin(t * 2.1 + 1), d["rz"])
        elif a > 0:
            s = math.exp(-2.5 * a) * math.sin(a * 13) * 0.09
            e.scale = (d["scale"] * (1 + s), d["scale"] * (1 + s), d["scale"] * (1 - s))
    for f, (x, y), n, ph in ((her, FE, 1, 0.0), (him, FL, 2, 0.8)):
        h = [q for q in S["mood"] if q[0] <= t][-1]
        ex = h[n]
        f.animate(t, ex, ph)
        r = ex == "laugh"
        f.o.location = (x, y, 4.9 * 0.92 + (0.45 * abs(math.sin(t * 7 + ph)) if r else 0))
        ue = (t - S["cam"][1][0] - 0.45 - 0.2 * ph) / 0.7
        f.o.location.z += 42 * settle(ue) if x < 27 and ue < 1 else 0
        yy = 78 if n == 1 else 104
        f.o.rotation_euler = (0, 0, rad(yy))
        z = keys([(q[0], q[3]) for q in S["mood"]] if len(S["mood"]) > 1 else [(0, 0)], t)[0]
        f.head(z, 0, 4 * math.sin(t * 1.3 + ph))
        f.arm(1, 26, 6)
        f.arm(-1, 26, 6)
        if ex == "oh":
            f.arm(1, 110, 4)
            f.arm(-1, 110, 4)
    p, c, fo = path(S["cam"], t)
    aim(p, c, fo)
    cam.data.dof.use_dof = False


render(update)
