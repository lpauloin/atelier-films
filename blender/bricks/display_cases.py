"""display_cases.py: collector's display panels: full-length cut-out silhouettes, thick, on studded stands; the camera travels along the panels and each figurine lands as it passes.
Usage: blender -b -P display_cases.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {duration, groups: [{background, wall, fig: [{img, contour: [[x, y]...] (height 1), ap (width / height)}]}], stops: [(t, position index)]}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *
from mathutils.geometry import tessellate_polygon

world(top="#D8ECFB", bottom="#4B93DC", background="#0F4FB4", strength=0.5)
pl = plastic()
HF = 12.0
STEP = 6.4
F = []
x = 0.0
X = []


def silhouette(d):
    c = [(p[0] * HF, p[1] * HF) for p in d["contour"]]
    n = len(c)
    e = 0.42
    V = [(a, -e, z) for a, z in c] + [(a, 0, z) for a, z in c]
    T = tessellate_polygon([[Vector((a, z, 0)) for a, z in c]])
    FA, MI = [], []
    for t in T:
        a, b, g = (Vector((*c[i], 0)) for i in t)
        s = (b - a).cross(g - a).z
        t = tuple(t) if s > 0 else tuple(t[::-1])
        FA += [t, tuple(n + i for i in t[::-1])]
        MI += [0, 1]
    area = sum(c[i][0] * c[(i + 1) % n][1] - c[(i + 1) % n][0] * c[i][1] for i in range(n))
    for i in range(n):
        j = (i + 1) % n
        q = (i, i + n, j + n, j)
        FA.append(q if area < 0 else q[::-1])
        MI.append(1)
    me = bpy.data.meshes.new("fig")
    me.from_pydata(V, [], FA)
    bl = plastic(roughness=0.3)
    me.materials.append(printed(d["img"], 0.5))
    me.materials.append(bl)
    me.polygons.foreach_set("material_index", MI)
    uv = me.uv_layers.new()
    w = d["ap"] * HF
    for l in me.loops:
        p = me.vertices[l.vertex_index].co
        uv.data[l.index].uv = (p.x / w + 0.5, p.z / HF)
    o = bpy.data.objects.new("fig", me)
    o.color = (*lin(WHITE), 1)
    sc.collection.objects.link(o)
    return o


def panel(x0, x1, c, z1=20):  # studded back wall, facing us
    w = int(round(x1 - x0))
    o = make_object(plate(w, z1, seg=10), pl, c, ((x0 + x1) / 2, 4.2, z1 / 2), rot=(math.pi / 2, 0, 0))
    return o


for g in S["groups"]:
    L = [max(STEP, d["ap"] * HF + 1.6) for d in g["fig"]]
    tot = math.ceil(sum(L) / 2) * 2 + 4
    x0 = x
    wall, ty = g["wall"], g["background"]
    panel(x0, x0 + tot, wall)
    make_object(plate(tot, 14, seg=10), pl, ty, (x0 + tot / 2, -1.6, 0))
    make_object(brick(tot, 15, 1.0, False), pl, WHITE, (x0 + tot / 2, -1.6, 19.4))
    lamp((x0 + tot / 2, -3.6, 19.2), (x0 + tot / 2, 0.5, 4), tot * 0.8, 900 * tot / 40 * g.get("lum", 1.0), "#FFFFFF")
    make_object(brick(tot, 0.35, 0.3, False), plastic(roughness=0.4, glow=6.0), "#EAF6FF", (x0 + tot / 2, -7.6, 19.2))
    for u in (x0, x0 + tot):
        [make_object(brick(1, 15, 1.2, k == 15), pl, WHITE if k % 2 else ty, (u, -1.6, k * 1.2 + 0.2)) for k in range(16)]
    make_object(brick(tot, 1, 1.2), pl, WHITE, (x0 + tot / 2, -8.4, -1.2))
    make_object(brick(tot, 1, 1.2, False), pl, BLUE, (x0 + tot / 2, -8.4, -2.4))
    a = x0 + 2 + (tot - 4 - sum(L)) / 2
    for d, w in zip(g["fig"], L):
        cx = a + w / 2
        a += w
        ws = max(4, min(8, 2 * math.ceil((d["ap"] * HF * 0.8) / 2)))
        so = [
            make_object(brick(ws, 4, 1.2), pl, WHITE if ty != PALE else BLUE, (cx, -0.5, 0.02)),
            make_object(brick(ws, 4, 0.4), pl, d.get("plinth", SKY), (cx, -0.5, 1.22)),
        ]
        F.append((silhouette(d), cx, so))
        X.append(cx)
    x += tot + 1.0
make_object(brick(x + 80, 1, 60, False), pl, "#0F4FB4", (x / 2, 5, -30))
lamp((X[len(X) // 2], -45, 26), (X[len(X) // 2], 0, 6), 60, 26000, "#F2F8FF")


def px(i):
    j = int(min(max(i, 0), len(X) - 1))
    k = min(j + 1, len(X) - 1)
    return X[j] + (X[k] - X[j]) * (i - j)


A = S["stops"]


def pos(t):  # continuous speed (monotone Catmull-Rom curve)
    if t <= A[0][0]:
        return px(A[0][1])
    for n, (a, b) in enumerate(zip(A, A[1:])):
        if t <= b[0]:
            P = [px(q[1]) for q in A]
            TT = [q[0] for q in A]
            h = b[0] - a[0]
            s = (t - a[0]) / h
            m = lambda i: 0 if i in (0, len(A) - 1) else (P[i + 1] - P[i - 1]) / (TT[i + 1] - TT[i - 1])
            return (2 * s**3 - 3 * s * s + 1) * P[n] + (s**3 - 2 * s * s + s) * h * m(n) + (-2 * s**3 + 3 * s * s) * P[n + 1] + (s**3 - s * s) * h * m(n + 1)
    return px(A[-1][1])


QU = []
for _, cx, _ in F:
    q = 0.0
    while q < S["duration"] and pos(q) < cx - 11.5:
        q += 1 / FPS
    QU.append(q)


def update(t):
    x = pos(t)
    for (o, cx, so), q in zip(F, QU):
        u = (t - q - 0.15) / 0.6 if q > 0 else (t - 0.05 - 0.28 * (cx - X[0]) / STEP) / 0.6
        k = settle(u)
        an = 0.0 if u < 0.8 else 0.05 * math.exp(-(u - 0.8) * 2.2) * math.sin((u - 0.8) * 9)
        o.location = (cx, -0.2, 1.68 + 9 * k)
        o.rotation_euler = (0, an, math.tau * min(1, max(0, k)) ** 1.5 + math.radians(max(-14, min(14, (x - cx) * 1.1))))
    aim((x + 1.5 * math.sin(t * 0.4), -40, 9.6), (x, 0, 8.1), 54)


render(update)
