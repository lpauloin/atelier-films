"""display_cabinet.py: THE WITNESSES' GREAT DISPLAY CABINET. A giant collector's cabinet: the red thread traces each
compartment, the bricks build it, the witness (cut-out photo, never retouched) lands on its stand; at the end everyone
is there, the cabinet lights up and the convertible arrives.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P display_cabinet.py -- scenario.json out/ i0 i1 W H samples [--redo]

Scenario keys:
    "duration"    duration
    "cells"    [{"fig", "x", "z", "l", "h", "t", "background": [a, b], "icon", "scale"}, ...]: one compartment per witness
               (cut-out photo, position, width, height, time it is built, back wall, icon, scale)
    "end"      when the cabinet lights up
    "cam"      camera keys
    "car"  [t0, t1, x0, x1]: the convertible drives from x0 to x1 between t0 and t1
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]
from figurines import *
from mathutils.geometry import tessellate_polygon

T = S["duration"]
rnd = random.Random(5)
pl = plastic(roughness=0.22)
HF = 12.0
PI = []
fworld = world(top="#BFDDFA", bottom="#2E6FD0", background="#0F3F9E", strength=0.42, horizon="#2E74DC")
lamp((-50, -90, 80), (0, 0, 18), 40, 60000, "#FFF4E4")
lamp((70, -70, 40), (0, 0, 16), 40, 22000, "#BBD8FF")
table = plate(48, 48, seg=10)
[make_object(table, pl, BLUE, (48 * i, 48 * j - 6, 0)) for i in range(-4, 5) for j in range(-3, 4)]
IC = dict(
    heart=("01010", "11111", "11111", "01110", "00100"),
    star=("00100", "11111", "01110", "11011", "10001"),
    flower=("01010", "11111", "01210", "11111", "01010"),
    sun=("10101", "01110", "11111", "01110", "10101"),
    note=("00111", "00101", "00101", "11011", "11011"),
    boat=("00100", "00110", "00111", "11111", "01110"),
    moon=("01110", "11000", "11000", "11000", "01110"),
    gift=("01010", "11211", "22222", "11211", "11211"),
    fish=("00000", "10110", "11121", "10110", "00000"),
    balloon=("01110", "11111", "11111", "01110", "00100"),
    cake=("00200", "01110", "01110", "11111", "11111"),
    parasol=("01110", "11111", "00100", "00100", "00110"),
    tree=("00100", "01110", "11111", "00200", "00200"),
)


def photo_(f):
    """photo rendered as it is: pure emission, no tint, no reflection"""
    m = bpy.data.materials.new("photo")
    m.use_nodes = True
    nt = m.node_tree
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f, check_existing=True)
    t.interpolation = "Cubic"
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], node(m, "OUTPUT_MATERIAL").inputs[0])
    return m


def add_piece(o, q0, q1, d=(0, -22, 12), turn=0.6):
    PI.append((o, o.location.copy(), q0, q1, Vector(d), o.rotation_euler.copy(), turn))
    return o


def silhouette(d, H_):
    c = [(p[0] * H_, p[1] * H_) for p in d["contour"]]
    n = len(c)
    e = 0.42
    V = [(a, -e, z) for a, z in c] + [(a, 0, z) for a, z in c]
    TT = tessellate_polygon([[Vector((a, z, 0)) for a, z in c]])
    FA, MI = [], []
    for t in TT:
        a, b_, g = (Vector((*c[i], 0)) for i in t)
        s = (b_ - a).cross(g - a).z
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
    me.materials.append(photo_(d["img"]))
    me.materials.append(plastic(roughness=0.3))
    me.polygons.foreach_set("material_index", MI)
    uv = me.uv_layers.new()
    w = d["ap"] * H_
    for l in me.loops:
        p = me.vertices[l.vertex_index].co
        uv.data[l.index].uv = (p.x / w + 0.5, p.z / H_)
    o = bpy.data.objects.new("fig", me)
    o.color = (*lin(WHITE), 1)
    sc.collection.objects.link(o)
    return o


CA = []
neon = []
for n, c in enumerate(S["cells"]):
    x, z, l, h, t = c["x"], c["z"], c["l"], c["h"], c["t"]
    a, b_ = c["background"]
    k = l / max(1, round(l / 3))
    nl = round(l / k)
    nz = int(round(h / 1.2))
    P = [(x, z), (x - l / 2, z), (x - l / 2, z + h), (x + l / 2, z + h), (x + l / 2, z), (x, z)]
    L_ = []
    for p, q in zip(P, P[1:]):
        L_ += [(p[0] + (q[0] - p[0]) * i / 24, -5.6, p[1] + (q[1] - p[1]) * i / 24) for i in range(24)]
    fi = Thread(L_ + [(x, -5.6, z)], 0.19, glow=0.5)
    for j in range(nz):  # back wall laid in cross bond
        for i in range(nl + j % 2):
            w = k / 2 if j % 2 and i in (0, nl) else k
            cx = x - l / 2 + (w / 2 if i == 0 else k * i + (0 if j % 2 and i < nl else (k / 2 if not j % 2 else -k / 4)))
            add_piece(
                make_object(brick(1, 1, 1.2, False, play=0.012), pl, a if (i * 5 + j * 3) % 7 else b_, (cx, 1.2, z + 1.2 * j)),
                t + 0.25 + 0.55 * j / nz + 0.1 * rnd.random(),
                0.5,
                (rnd.uniform(-6, 6), -14, 16),
            ).scale = (w, 1.6, 1)
    for s_ in (-1, 1):
        for j in range(nz):
            add_piece(
                make_object(brick(1, 6, 1.2, j == nz - 1, seg=8), pl, WHITE if j % 2 else SKY, (x + s_ * l / 2, -2.4, z + 1.2 * j)),
                t + 0.30 + 0.5 * j / nz,
                0.45,
                (s_ * 9, -10, 8),
            )
    for i in range(int(l)):
        add_piece(make_object(brick(1, 6, 1.0, True, seg=8), pl, "#F5F8FB", (x - l / 2 + 0.5 + i, -2.4, z - 0.9)), t + 0.1 + 0.25 * i / l, 0.4, (0, -8, -6))
    add_piece(
        make_object(
            brick(l + 1, 6.6, 1.2, True, seg=8) if l == int(l) else brick(int(l) + 1, 6, 1.2, True, seg=8), pl, "#2C86E8" if n % 2 else BLUE, (x, -2.4, z + h)
        ),
        t + 0.95,
        0.5,
        (0, 0, 14),
        0.2,
    )
    m = plastic(roughness=0.4, glow=5.0 + n * 1e-4)
    neon.append((node(m, "BSDF_PRINCIPLED").inputs["Emission Strength"], t + 1.3))
    add_piece(make_object(brick(1, 1, 0.3, False), m, "#FFF6DC", (x, -4.9, z + h - 0.45)), t + 1.0, 0.3, (0, -6, 0), 0).scale = (l - 1.6, 0.5, 1)
    la = lamp((x, -4.4, z + h - 0.7), (x, -0.6, z + h * 0.35), l * 0.7, 0, "#FFF8EC")
    ec = c.get("scale", 1.0)
    ws = max(4, min(l - 2, 2 * math.ceil(c["fig"]["ap"] * HF * ec * 0.45)))
    for q, (w, d_, e, co) in enumerate(((ws, 4, 1.2, WHITE), (max(2, ws - 1), 3, 0.4, c.get("plinth", YELLOW)))):
        add_piece(make_object(brick(int(w), d_, e, True, seg=8), pl, co, (x, -1.9, z + 0.1 + 1.2 * q)), t + 0.75 + 0.12 * q, 0.45, (0, -10, 10))
    fg = silhouette(c["fig"], HF * ec)
    G = IC[c["icon"]]
    ci = c.get("ci", YELLOW)
    for j, r in enumerate(G):
        for i, v in enumerate(r):
            if v != "0":
                add_piece(
                    make_object(
                        brick(1, 1, 0.5, True, seg=8),
                        pl,
                        ci if v == "1" else WHITE,
                        (x + (i - 2) * 0.62, -5.75, z + h + 2.55 - 0.62 * j),
                        rot=(math.pi / 2, 0, 0),
                    ),
                    t + 1.2 + 0.25 * rnd.random(),
                    0.4,
                    (rnd.uniform(-5, 5), -12, 9),
                ).scale = (0.62, 0.62, 0.7)
    CA.append((x, z, l, h, t, fi, fg, la, n))
Z1 = max(c["z"] + c["h"] for c in S["cells"])
X1 = max(c["x"] + c["l"] / 2 for c in S["cells"]) + 1.0
tf = S["end"]
for i in range(int(2 * X1 / 4) + 1):  # base and pediment of the big cabinet
    for j in range(7):
        add_piece(
            make_object(
                brick(4, 8, 1.2, j == 6, seg=8), pl, (WHITE if j == 3 else ("#0F55B8" if (i + j) % 2 else BLUE)), (-X1 + 2 + 4 * i, -2.6, 0.02 + 1.2 * j)
            ),
            -1,
            0.1,
        )
    for j in range(3):
        abs(-X1 + 2 + 4 * i) < X1 - 4 * j - 2 and add_piece(
            make_object(brick(4, 6, 1.2, True, seg=8), pl, (WHITE, SKY, BLUE)[j], (-X1 + 2 + 4 * i, -2.2, Z1 + 1.25 + 1.2 * j)),
            tf + 0.02 * abs(i - X1 / 4) + 0.15 * j,
            0.5,
            (0, 0, 18),
        )
BULBS = []
am = lathe([(0.05, -0.5), (0.42, -0.3), (0.5, 0.05), (0.3, 0.42), (0.05, 0.5)], 14)
for i in range(46):
    u = i / 45
    x = -X1 + 2 * X1 * u
    m = plastic(roughness=0.3, glow=0.001 + i * 1e-6)
    o = make_object(am, m, "#FFE3A0", (x, -6.2, Z1 + 5.6 + 1.6 * math.cos(u * math.tau * 5) - 2.2 * abs(u - 0.5)))
    add_piece(o, tf + 0.3 + 0.5 * abs(u - 0.5) * 2, 0.3, (0, -4, 9), 0)
    BULBS.append((node(m, "BSDF_PRINCIPLED").inputs["Emission Strength"], i))
FG = Thread([(-X1 + 2 * X1 * i / 300, -6.2, Z1 + 6.1 + 1.6 * math.cos(i / 300 * math.tau * 5) - 2.2 * abs(i / 300 - 0.5)) for i in range(301)], 0.16, glow=0.5)
from convertible import auto, assemble, drive, P as CAR

her, him, steering_wheel = install(auto, CAR, "aodai_red", "aodai_blue")
auto.scale = (0.52,) * 3
auto.rotation_euler = (0, 0, math.pi)
assemble(0, 0, 0)
FR = Thread([(-90 + i * 0.4, -18 + 0.5 * math.sin(i * 0.11), 0.42) for i in range(420)], 0.24)
cols = ["#1467D8", "#5DB4F2", "#F5F8FB", "#F7B80F", "#C8141E"]
CO = [
    (
        make_object(brick(1, 1, 0.4, True, seg=8), pl, rnd.choice(cols)),
        rnd.uniform(-46, 46),
        rnd.uniform(5, 16),
        rnd.uniform(2.5, 5),
        rnd.random(),
        Euler((rnd.random() * 6, rnd.random() * 6, 0)),
    )
    for _ in range(170)
]
DONE = set()


def update(t):
    for n, (o, p, q0, du, d, r, to) in enumerate(PI):
        if n in DONE:
            continue
        u = (t - q0) / du
        hide(o, u <= 0)
        k = settle(u) if 0 < u < 1 else 0
        o.location = p + d * k if u < 0.82 else p + d * (0.35 * k)
        o.rotation_euler = (r.x + to * k * 2, r.y - to * k * 2, r.z + to * k) if 0 < u < 0.82 else r
        if u >= 1:
            DONE.add(n)
    for x, z, l, h, t0, fi, fg, la, n in CA:
        fi.trace(0, smooth((t - t0 + 0.15) / 0.75))
        u = (t - t0 - 0.95) / 0.65
        hide(fg, u <= 0)
        k = max(0, settle(u)) if u < 1 else 0
        fg.location = (x, -1.9, z + 1.72 + 9 * k)
        an = 0 if u < 0.8 else 0.05 * math.exp(-(u - 0.8) * 1.6) * math.sin((u - 0.8) * 7)
        fg.rotation_euler = (0, an, rad(78) * k**1.2 * (1 if n % 2 else -1) + rad(3.5) * math.sin(t * 0.9 + n))
        la.data.energy = 330 * (l / 9) ** 1.3 * smooth((t - t0 - 1.2) / 0.3)
    for e, q in neon:
        e.default_value = 5 * smooth((t - q) / 0.15) * (0.25 if 0 < t - q - 0.15 < 0.07 else 1)
    for e, i in BULBS:
        e.default_value = 1.2 + 5 * max(0, math.sin(t * 6.8 - i * 0.9)) ** 2 if t > tf + 0.9 else 0.05
    FG.trace(0, smooth((t - tf) / 0.9))
    a, b_, xa, xb = S["car"]
    s = smooth((t - a) / (b_ - a))
    auto.location = (xa + (xb - xa) * s, -18, 0.1)
    bpy.context.view_layer.update()
    drive(t)
    FR.trace(0, (auto.location.x - 19 + 90) / 167.6)
    her.animate(t, "laugh" if t > b_ - 0.5 else "smile")
    him.animate(t, "laugh" if t > b_ - 0.2 else "smile", 0.8)
    her.head(56)
    him.head(52)
    her.arm(1, 158, 18 + 16 * math.sin(t * 8.5))
    him.arm(1, *keys([(0, 62, -4), (b_ - 0.3, 62, -4), (b_ + 0.2, 160, 10)], t))
    for o, x, y, v, ph, r in CO:
        q = t - tf - 1.0 - ph * 1.2
        hide(o, q < 0)
        q_ = max(0, q)
        z = Z1 + 1 + 17 * q_ - 7.5 * q_ * q_ * (v / 4)
        z = max(z, 0.1)
        o.location = (x + math.sin(q * 2 + ph * 6), y, z)
        o.rotation_euler = (r.x + q * 3 * (z > 0.2), r.y + q * 2 * (z > 0.2), ph * 6) if z > 0.2 else (0, 0, ph * 6)
    p, c, f = path(S["cam"], t)
    aim(p, c, f)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length - 1
    cam.data.dof.aperture_fstop = 1.6


render(update)
