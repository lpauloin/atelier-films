"""convertible.py: the red retro convertible built of bricks (no brand), an importable piece: imported by the brick scenes, not run on its own. Front toward -x, 36 studs long, wheels resting on z = 0.
P = [(object, final position, order 0..1, flight start, rotation)], wheels = [(objects, x, y)]; everything is parented to the empty object "auto": the whole car moves by moving auto."""

from brick_toolbox import *
from brick_toolbox import _stud

C = {}
RA, RB, ZR, Q = 5.5, 29.5, 3.2, 0.4
CR, MUSTARD, BLACK = "#C9D2DA", "#E2A72E", "#1B2230"


def top(x):
    if x < 12:
        return 5.6 + 4.6 * math.sin(max(0, x - 0.3) / 11.7 * math.pi / 2) ** 0.8
    if x < 26:
        return 10.2
    return 10.2 - 5.6 * ((x - 26) / 9.6) ** 2.1


for i in range(0, 36):
    x = i + 0.5
    for j in range(-8, 8):
        y = abs(j + 0.5)
        for k in range(5, 27):
            z = (k + 0.5) * Q
            hw = 6.0 if 9 < x < 28 else 6.0 * math.sqrt(max(0, 1 - ((9 - x) / 11.5) ** 2 if x <= 9 else 1 - ((x - 28) / 11) ** 2))
            h = top(x) - max(0, y - 2.6) ** 2 * (0.13 if x < 12 or x > 26 else 0.02)
            c = None
            if z >= 2.4 and z < h and y < hw:
                c = RED
                if 13 < x < 25 and y < hw - 1 and z > 4.4:
                    c = MUSTARD if (15.5 < x < 18 or 21.5 < x < 24.5) and z < 9.4 or z < 6.4 and x > 14.5 else None
            for R in (RA, RB):
                d = math.hypot(x - R, (z - ZR) * 1.0)
                e = 5.1 - max(0, y - 6.4) ** 2 * 0.75
                if d < 3.7 and y > 4.6:
                    c = None
                elif d < e and 4.6 < y < 8 and z > 2.2:
                    c = RED
            if RA + 4.4 < x < RB - 4.4 and 5 < y < 7.6 and 2 < z < 2.8:
                c = CR
            if c:
                C[(i, j, k)] = c
for j in range(-8, 8):
    for k in (8, 9):
        C[(-1, j, k)] = CR
        C[(36, j, k)] = CR
    if abs(j + 0.5) < 7:
        C[(0, j, 8)] = CR
        C[(35, j, 8)] = CR
for i in range(25, 34):  # folded white soft top
    for j in range(-5, 5):
        for k in range(24, 31):
            z = (k + 0.5) * Q
            if z > top(i + 0.5) - 0.9 and z < 12.3 - 0.10 * abs(i - 28) ** 1.5 - 0.05 * (j + 0.5) ** 2:
                C[(i, j, k)] = "#F8F8F6"
pl = plastic(roughness=0.2)
chrome = metal()
glass = plastic(roughness=0.05, clear=0.6)
BEFORE = set(sc.collection.objects)
auto = bpy.data.objects.new("auto", None)
sc.collection.objects.link(auto)
auto.empty_display_size = 1
P = []
rnd = random.Random(8)


def add_piece(o, x, y, z, q, d=(0, 0, 16)):
    P.append((o, Vector((x, y, z)), q, Vector(d), o.rotation_euler.copy()))


V = voxels(C)
kmax = max(v[2] for v in V)
for x, y, k, w, l, c, t in V:
    add_piece(
        make_object(brick(w, l, Q, t, seg=10), chrome if c == CR else pl, c),
        x,
        y,
        k * Q,
        0.02 + 0.72 * k / kmax + 0.12 * x / 36 + rnd.random() * 0.03,
        (rnd.uniform(-5, 5), rnd.uniform(-5, 5), rnd.uniform(12, 22)),
    )
for k in range(9):  # raked windshield
    x, z = 12.4 + 0.34 * k, 10.2 + Q * k
    for y in (-5.5, 5.5):
        add_piece(make_object(brick(1, 1, Q, k == 8), pl, RED), x, y, z, 0.80 + 0.012 * k)
    if k < 8:
        add_piece(make_object(brick(1, 10, Q, False), glass, "#BFE4FF"), x, 0, z, 0.80 + 0.012 * k)
    else:
        [add_piece(make_object(brick(1, 2, Q), pl, RED), x, y, z, 0.9) for y in (-4, -2, 0, 2, 4)]


def flower(x, y, z, c, q):
    bm = bmesh.new()
    [_stud_f(bm, 0.34 * math.cos(a * math.tau / 5), 0.34 * math.sin(a * math.tau / 5)) for a in range(5)]
    me = finish(bm, "flower")
    add_piece(make_object(me, pl, c, rot=(rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4), rnd.random() * 6)), x, y, z, q)
    b = bmesh.new()
    bmesh.ops.create_uvsphere(b, u_segments=10, v_segments=6, radius=0.2)
    add_piece(make_object(finish(b, "heart"), pl, YELLOW), x, y, z + 0.32, q)


def _stud_f(bm, x, y):
    _stud(bm, x, y, 0, 10, 0.3, 0.24, 0.06)


for i in range(46):
    x, y = 2.6 + 9.0 * rnd.random(), rnd.uniform(-3.4, 3.4)
    flower(
        x,
        y,
        top(x) - 0.13 * max(0, abs(y) - 2.6) ** 2 + 0.35 + rnd.random() * 0.7,
        rnd.choice(["#FFFFFF", "#FFFFFF", "#F6B6CC", "#F9D3E0", "#EFF6FF"]),
        0.90 + 0.004 * i / 2,
    )


def lathe(profile, seg=40):
    """solid of revolution around y: profile [(radius, y)]"""
    bm = bmesh.new()
    A = [[bm.verts.new((r * math.cos(math.tau * i / seg), y, r * math.sin(math.tau * i / seg))) for i in range(seg)] for r, y in profile]
    for a, b in zip(A, A[1:]):
        [bm.faces.new((a[i], b[i], b[(i + 1) % seg], a[(i + 1) % seg])) for i in range(seg)]
    bm.faces.new(A[0])
    bm.faces.new(A[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finish(bm, "lathe")


wheels = []
pn, fl, hub = (
    lathe([(2.5, -0.9), (3.05, -0.95), (3.2, -0.7), (3.2, 0.7), (3.05, 0.95), (2.5, 0.9)]),
    lathe([(1.6, -0.99), (2.75, -1.0), (2.75, 0.99), (1.6, 1.0)]),
    lathe([(0.02, -1.3), (0.6, -1.28), (0.85, -1.12), (0.95, -1.05), (1.7, -1.04), (1.7, 1.0), (0.02, 1.0)]),
)
for X in (RA, RB):
    for y in (-6.5, 6.5):
        r = [make_object(pn, pl, BLACK), make_object(fl, pl, "#FAFAF7"), make_object(hub, chrome, CR)] + [
            make_object(brick(0.3, 0.3, 0.3, False), chrome, CR) for _ in range(5)
        ]
        wheels.append((r, X, y))
for y in (-5.9, 5.9):  # headlights and turn signals
    o = make_object(lathe([(0.02, -0.35), (0.7, -0.3), (1.05, 0), (1.05, 0.8)]), plastic(roughness=0.05, glow=0.35), "#FFFDF2", rot=(0, 0, -math.pi / 2))
    add_piece(o, 1.2, y, 6.6, 0.8)
    add_piece(make_object(brick(2, 1, Q), pl, "#F58A1F"), 4.4, y, 8.35, 0.86)
for k in range(3):
    add_piece(make_object(brick(1, 1, 0.8, False), pl, WHITE, rot=(0.2 * k, 0, 0)), 20 + 0.1 * k, -6.45 - 0.12 * k, 7.6 - 0.75 * k, 0.93)
for o in list(sc.collection.objects):
    if o.type == "MESH" and o.parent is None and o not in BEFORE:
        o.parent = auto


def assemble(t, start, end):
    """places the car piece by piece between debut and fin (seconds); fin <= debut = already assembled"""
    for o, p, q, d, r0 in P:
        if end <= start:
            o.location = p
            continue
        u = (t - start - q * (end - start - 0.62)) / 0.62
        k = settle(u)
        hide(o, u <= 0)
        o.location = p + (d * k if u < 0.82 else Vector((0, 0, d.z * k * 0.3)))


def drive(t, start=0, end=0):
    """wheels at their place, turned according to the distance travelled by auto (driving direction = its front)"""
    g = 1.0 if end <= start else 1 - (1 - min(1.0, max(0.0, (t - start) / (0.22 * (end - start))))) ** 3
    av = auto.matrix_world.to_3x3() @ Vector((-1, 0, 0))
    s = Vector(auto.location).dot(av) if end <= start or g >= 1 else 0
    for r, X, y in wheels:
        dx = (1 - g) * (26 if X > 15 else -26)
        an = -(s - dx) / 3.2
        for n, o in enumerate(r):
            if n < 3:
                o.location = (X + dx, y, ZR)
                o.rotation_euler = (0, an, math.pi if n in (1, 2) and y > 0 else 0)
            else:
                b = -an + n * math.tau / 5
                o.location = (X + dx + 1.32 * math.cos(b), y + (-1.05 if y < 0 else 1.0), ZR + 1.32 * math.sin(b) - 0.15)
            hide(o, g <= 0)
