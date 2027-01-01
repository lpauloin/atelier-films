"""fans.py: THE WITNESSES' FANS in the brick world. The red thread traces the arc, the fan opens (real photos on
the blades), bricks build a base underneath and a crown around it; at the end the bride and groom rise between the two fans.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P fans.py -- scenario.json out/ i0 i1 W H samples [--redo]

Scenario keys:
    "blades"   for each of the two fans, the list of photo files shown on its blades
    "built"    three [a0, a1, a2] lists of times: the building of the left fan, of the right fan, and of the round photo
    "opens"   for each fan, [t0, t1]: when it opens
    "round"    file of the round photo of the bride and groom, which rises between the two fans
    "cam"     camera keys [(t, position, target, focal), ...]
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]
from figurines import *
from mathutils.geometry import tessellate_polygon

rnd = random.Random(3)
pl = plastic(roughness=0.22)
world(top="#BFDDFA", bottom="#2E6FD0", background="#0F3F9E", strength=0.5, horizon="#2E74DC")
lamp((-50, -80, 70), (0, 0, 14), 36, 60000, "#FFF4E4")
lamp((70, -60, 40), (0, 0, 14), 40, 20000, "#BBD8FF")
table = plate(48, 48, seg=10)
[make_object(table, pl, BLUE, (48 * i, 48 * j - 6, 0)) for i in range(-4, 5) for j in range(-3, 4)]
E_ = 17.0
R = 1.45 * E_
DX, R0, R1 = 0.26 * E_, -0.08 * E_, 1.47 * E_
HALF_ANGLE = rad(8.05)
STEP = rad(15.9)
Z0 = 6.4
X_ = (-30.0, 30.0)


def photo_(f):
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


def contour():
    w = lambda r: max(0.5, r * math.tan(HALF_ANGLE))
    g = [(-w(r), r) for r in np.linspace(0, R - 0.9, 14)]
    sw = w(R - 0.9)
    top = [(-sw + 2 * sw * u, R - 0.9 + 0.9 * math.sin(math.pi * u) ** 0.75) for u in np.linspace(0, 1, 19)][1:-1]
    bottom = [(0.5 * math.cos(q), 0.5 * math.sin(q)) for q in np.linspace(0, -math.pi, 7)][1:-1]
    return [(float(a), float(b_)) for a, b_ in g + top + [(-x, y) for x, y in g[::-1]] + bottom]


C = contour()
N_ = len(C)
TT = tessellate_polygon([[Vector((x, y, 0)) for x, y in C]])
GOLD = metal()


def blade(img):
    e = 0.14
    V = [(x, -e / 2, y) for x, y in C] + [(x, e / 2, y) for x, y in C]
    F, MI = [], []
    for q in TT:
        (ax, ay), (bx, by), (cx, cz) = (C[i] for i in q)
        q = tuple(q) if (bx - ax) * (cz - ay) - (by - ay) * (cx - ax) > 0 else tuple(q[::-1])
        F += [q, tuple(N_ + i for i in q[::-1])]
        MI += [0, 1]
    F += [(i, i + N_, (i + 1) % N_ + N_, (i + 1) % N_) for i in range(N_)]
    MI += [1] * N_
    me = bpy.data.meshes.new("blade")
    me.from_pydata(V, [], F)
    me.materials.append(photo_(img))
    me.materials.append(plastic(roughness=0.3))
    me.polygons.foreach_set("material_index", MI)
    uv = me.uv_layers.new()
    for l in me.loops:
        p = me.vertices[l.vertex_index].co
        uv.data[l.index].uv = ((p.x + DX) / 2 / DX, (p.z - R0) / (R1 - R0))
    o = bpy.data.objects.new("blade", me)
    o.color = (*lin("#E8C25C"), 1)
    sc.collection.objects.link(o)
    return o


PI = []


def add_piece(o, q0, du, d):
    PI.append((o, o.location.copy(), q0, du, Vector(d), o.rotation_euler.copy()))


EV = []
for n, X in enumerate(X_):
    a0, a1, a2 = S["built"][n]
    L = [blade(f) for f in S["blades"][n]]
    am = STEP * 2.5 + HALF_ANGLE
    for i, o in enumerate(L):
        o.location = (X, -0.17 * i, Z0)
    P = [(X, -1.3, Z0)] + [(X + (R + 0.9) * math.sin(a), -1.3, Z0 + (R + 0.9) * math.cos(a)) for a in np.linspace(-am - 0.02, am + 0.02, 90)] + [(X, -1.3, Z0)]
    Q = [(X - 40, -9, 0.5), (X - 26, -8, 0.5), (X - 12, -4, 0.5), (X - 4, -2.4, 1.6)]
    Q = [Q[0]] + [tuple(np.array(a) + (np.array(b_) - np.array(a)) * u) for a, b_ in zip(Q, Q[1:]) for u in np.linspace(0, 1, 12)[1:]]
    seg = lambda a, b_, k=26: [tuple(np.array(a) + (np.array(b_) - np.array(a)) * u) for u in np.linspace(0, 1, k, endpoint=False)]
    fi = Thread(Q + seg(Q[-1], P[0], 8) + seg(P[0], P[1]) + P[1:-1] + seg(P[-2], P[-1]) + [P[-1]], 0.27, glow=0.5)
    for k in range(5):  # stepped base
        w = 20 - 3 * k if k < 4 else 6
        for i in range(int(w / 2)):
            add_piece(
                make_object(
                    brick(2, 8 - k, 1.2, True, seg=8),
                    pl,
                    (WHITE, BLUE, SKY, WHITE, YELLOW)[k] if (i + k) % 5 else "#CFE8FA",
                    (X - w / 2 + 1 + 2 * i, 0.6, 1.2 * k),
                ),
                a0 + 0.22 * k + 0.03 * i,
                0.5,
                (rnd.uniform(-8, 8), -10, 16),
            )
    cs = (("#0F55B8", BLUE, "#F5F8FB"), ("#5DB4F2", "#F5F8FB", "#CFE8FA"))[n]
    for r in range(3):  # crown of bricks around the arc
        k = 30 + 3 * r
        ra = R + 2.6 + 1.25 * r
        for i in range(k):
            a = -am - 0.06 + (2 * am + 0.12) * (i + 0.5) / k
            w = (2 * am + 0.12) * ra / k
            o = make_object(
                brick(1, 3 - r * 0.6 if False else 2, 1.2, True, seg=8),
                pl,
                cs[r] if (i % 6) else YELLOW,
                (X + ra * math.sin(a), 1.2, Z0 + ra * math.cos(a)),
                rot=(0, a, 0),
            )
            o.scale = (w * 0.985, 1, 1)
            add_piece(o, a1 + (a2 - a1 - 0.4) * (i / k) * 0.8 + 0.12 * r, 0.5, (30 * math.sin(a), -9, 26 * math.cos(a)))
    EV.append((L, fi, n))
a0, a1, a2 = S["built"][2]
ME = empty((0, -3, 0))
bm = bmesh.new()
uv = bm.loops.layers.uv.new()
r = 9.0
f = bm.faces.new([bm.verts.new((r * math.cos(a), 0, r * math.sin(a))) for a in [math.tau * i / 90 for i in range(90)]])
for l in f.loops:
    l[uv].uv = (0.5 + l.vert.co.x / r / 2, 0.5 + l.vert.co.z / r / 2)
me = bpy.data.meshes.new("round")
bm.to_mesh(me)
me.materials.append(photo_(S["round"]))
RO = bpy.data.objects.new("round", me)
sc.collection.objects.link(RO)
RO.parent = ME
RO.location = (0, -0.9, 0)
for i in range(36):
    a = math.tau * i / 36
    o = make_object(brick(1.62, 2, 1.4, True, seg=8), pl, YELLOW if i % 3 else RED, ((r + 0.1) * math.sin(a), 0, (r + 0.1) * math.cos(a)), rot=(0, a, 0))
    o.parent = ME
    add_piece(o, a0 + 0.8 * i / 36, 0.45, (16 * math.sin(a), -12, 16 * math.cos(a)))
for k in range(8):
    add_piece(
        make_object(brick(4 - (k > 1) * 2, 3, 1.2, k < 2, seg=8), pl, WHITE if k % 2 else BLUE, (0, -2.4, 1.2 * k)), a0 - 0.2 + 0.05 * k, 0.4, (0, -8, 10)
    )
LI = Thread(
    [
        (-30 + 60 * u, -4.6 - 1.2 * math.sin(math.pi * u), Z0 - 1 - 4.2 * math.sin(math.pi * u) + 1.2 * math.sin(3 * math.pi * u))
        for u in np.linspace(0, 1, 200)
    ],
    0.30,
    glow=0.5,
)


def update(t):
    for o, p, q0, du, d, r_ in PI:
        u = (t - q0) / du
        hide(o, u <= 0)
        k = settle(u) if 0 < u < 1 else 0
        o.location = p + d * (k if u < 0.82 else 0.3 * k)
        o.rotation_euler = (r_.x + 1.6 * k, r_.y - 1.2 * k, r_.z + k) if 0 < u < 0.82 else r_
    for L, fi, n in EV:
        a0, a1, a2 = S["built"][n]
        o0, o1 = S["opens"][n]
        fi.trace(0, smooth((t - a0) / (a1 - a0 + 0.2)))
        u = min(1, max(0, (t - o0) / (o1 - o0)))
        A = STEP * 5 * u * u * (3 - 2 * u)
        v = smooth((t - a0 - 0.9) / 0.5)
        for i, o in enumerate(L):
            rb = 0.06 * math.exp(-4.5 * (t - o1)) * math.sin(14 * (t - o1)) * i / 6 if t > o1 else 0
            o.rotation_euler = (0, max(0, A - (5 - i) * STEP) - A / 2 * 1.0 - (2.5 * STEP - A / 2) * 0 - rb + 0.012 * math.sin(t * 1.1 + n), 0)
            hide(o, v <= 0)
            o.location.z = Z0 - 26 * (1 - v)
    a0, a1, a2 = S["built"][2]
    k = smooth((t - a0) / 1.1)
    hide(RO, t < a0 + 0.5)
    ME.location = (0, -3, 19.5 - 8 * (1 - k))
    RO.scale = (max(0.01, smooth((t - a0 - 0.55) / 0.6)),) * 3
    ME.rotation_euler = (0, 0.03 * math.sin(t * 1.2), 0)
    LI.trace(0, smooth((t - a1 + 0.3) / 1.1))
    p, c, f = path(S["cam"], t)
    aim(p, c, f)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length - 1
    cam.data.dof.aperture_fstop = 1.4


render(update)
