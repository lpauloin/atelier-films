"""city.py: THE CITY THAT BUILDS ITSELF. A single brick world on a blue table; the convertible arrives, the bricks burst out in a wave and build the district, a panel of
studs composes the photo, the camera moves into it until it fills the frame (exact on-screen match).
Usage: blender -b -P city.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {district (district): river | house | garden | island | night | tout, photo, colours[ny][nx], nx, ny, balls: [(u, v, radius/width, color)],
emblem: grid of the double-happiness sign, duration, t: {drives, building: [start, end], panel: [start, end], net: [start, end], balls: [start, end], dive}, panneaux: {district: photo} (overall view), titre: pieces}
The districts "piano" and "wishes" and the key "signboard" have their own branch further down (see the comments there)."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

Q, T = S["district"], S["duration"]
NIGHTS = Q in ("night", "all")
EVENING = Q in ("garden", "piano", "wishes")
ORDER = ["river", "house", "garden", "island"]
STEP_X = 250.0
YP = 34.0
F0 = 50.0
nx, ny = S.get("nx", 96), S.get("ny", 54)
D0 = 96 * F0 / 36
ZC = 38.0
rnd = random.Random(12)
pl = plastic(roughness=0.22)
mat_ = pl


def wear(m):  # real plastic: micro-scratches, uneven gloss
    nt = m.node_tree
    N = nt.nodes.new
    b = node(m, "BSDF_PRINCIPLED")
    tc = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 9.0, 1.4)
    mp.inputs["Rotation"].default_value = (0.3, 0.5, 0.8)
    n = N("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 5.0
    n.inputs["Detail"].default_value = 5.0
    r = N("ShaderNodeMapRange")
    r.inputs[1].default_value, r.inputs[2].default_value, r.inputs[3].default_value, r.inputs[4].default_value = 0.35, 0.7, 0.14, 0.36
    bu = N("ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.05
    bu.inputs["Distance"].default_value = 0.05
    li = nt.links.new
    li(tc.outputs["Object"], mp.inputs[0])
    li(mp.outputs[0], n.inputs[0])
    li(n.outputs[0], r.inputs[0])
    li(r.outputs[0], b.inputs["Roughness"])
    li(n.outputs[0], bu.inputs["Height"])
    li(bu.outputs[0], b.inputs["Normal"])
    b.inputs["Coat Weight"].default_value = 0.15
    b.inputs["Coat Roughness"].default_value = 0.08


wear(pl)
water = plastic(roughness=0.08, clear=0.28)
glass = plastic(roughness=0.06, glow=2.0 if NIGHTS else (1.6 if EVENING else 0.12))
lum = plastic(roughness=0.3, glow=3.2 if NIGHTS else (2.4 if EVENING else 0.25))
LUX = "#FFD98C" if (NIGHTS or EVENING) else "#D9EEFF"
# ---------- set pieces: [(object, x, y, z, z rotation, district)]
E = []
MOVING = []


def add(me, c, x, y, z, m=None, rz=0.0, rot=None):
    o = make_object(me, m or pl, c, (x, y, z), rot=rot or ((0, 0, rz) if rz else None))
    E.append((o, x, y, z))
    return o


_R = {}


def round_brick(r, h, seg=28, top=None):
    k = (r, h, top)
    if k not in _R:
        r2 = top if top is not None else r
        bm = bmesh.new()
        A = [
            [bm.verts.new((q * math.cos(math.tau * i / seg), q * math.sin(math.tau * i / seg), z)) for i in range(seg)]
            for q, z in ((r - 0.05, 0), (r, 0.05), (r2, h - 0.07), (r2 - 0.05, h - 0.02))
        ]
        for a, b in zip(A, A[1:]):
            [bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i])) for i in range(seg)]
        bm.faces.new(A[0][::-1])
        bm.faces.new(A[-1])
        if r2 <= 1.2:
            _t(bm, 0, 0, h - 0.03)
        _R[k] = finish(bm, "round")
    return _R[k]


from brick_toolbox import _stud as _t0, _box


def _t(bm, x, y, z):
    _t0(bm, x, y, z, 10)


def _leaf(L=9.0, l=1.5, droop=3.4, n=6):
    k = ("f", L)
    if k in _R:
        return _R[k]
    bm = bmesh.new()
    P = []
    for i in range(n + 1):
        u = i / n
        x = L * u
        z = 1.3 * math.sin(u * 2.2) - droop * u**2.2
        w = l * math.sin(math.pi * min(1, 0.12 + u * 0.88)) ** 0.6 * (1.12 if i % 2 else 0.86)
        P.append([bm.verts.new((x, s * w * q, z + dz - 0.25 * abs(s))) for dz in (0, 0.22) for s, q in ((-1, 1), (0, 1), (1, 1))])
    for a, b in zip(P, P[1:]):
        for i, j in ((3, 4), (4, 5)):
            bm.faces.new((a[i], b[i], b[j], a[j]))
        for i, j in ((0, 1), (1, 2)):
            bm.faces.new((a[j], b[j], b[i], a[i]))
        bm.faces.new((a[0], b[0], b[3], a[3]))
        bm.faces.new((a[5], b[5], b[2], a[2]))
    _R[k] = finish(bm, "leaf")
    return _R[k]


def palm_tree(x, y, h=20, lean=0.10, z=0):
    a = rnd.random() * math.tau
    for k in range(int(h / 1.2)):
        dx = lean * k * k * 0.055
        add(round_brick(0.95 if k % 2 else 0.82, 1.2, 14), "#A87B4C" if k % 2 else "#94693E", x + dx * math.cos(a), y + dx * math.sin(a), z + 1.2 * k)
    k = int(h / 1.2)
    dx = lean * k * k * 0.055
    X, Y = x + dx * math.cos(a), y + dx * math.sin(a)
    for n in range(9):
        add(_leaf(), "#2FA060" if n % 2 else "#48B873", X, Y, z + 1.2 * k + 0.2, rz=a + n * math.tau / 9 + 0.1)
    for n in range(3):
        add(ball(1.6), "#C9A24D", X + 1.1 * math.cos(a + n * 2.1), Y + 1.1 * math.sin(a + n * 2.1), z + 1.2 * k - 1.0).scale = (0.6,) * 3


def tree(x, y, h=10, r=4.6, c="#3AA765"):
    for k in range(int(h / 1.2)):
        add(round_brick(0.95, 1.2, 14), "#8A6239", x, y, 1.2 * k)
    add(ball(5.6), c, x, y, h + r * 0.62).scale = (r / 5.6, r / 5.6, r / 5.6 * 0.9)


def pin(x, y, h=22, z=0):
    a = rnd.uniform(-0.6, 0.6)
    for k in range(int(h / 1.2)):
        add(round_brick(0.95, 1.2, 14), "#7A5434", x + a * k * 0.10, y, z + 1.2 * k)
    for dx, dy, dz, r in ((0, 0, 0, 7), (-4, 1, -1.5, 4.6), (4.2, -1, -1.0, 5), (1, 3, 1.5, 4.5)):
        add(ball(5.6), rnd.choice(("#1F7F5C", "#2A8F68", "#23755A")), x + a * h / 12 + dx, y + dy, z + h + dz).scale = (r / 5.6, r / 5.6, r / 5.6 * 0.55)


def wall(x0, y0, w, h, c, axis="x", z=0, opening=lambda u, k: False, top=None):
    """wall in cross bond, bricks of 4; opening(u, row) = hole"""
    for k in range(int(h / 1.2)):
        u = -2 * (k % 2)
        while u < w:
            a, b = max(0, u), min(w, u + 4)
            u += 4
            if b - a < 1:
                continue
            segs = (
                [(a, b)]
                if not any(opening(v + 0.5, k) for v in range(int(a), int(b)))
                else [(v, v + 1) for v in range(int(a), int(b)) if not opening(v + 0.5, k)]
            )
            for a, b in segs:
                x, y = (x0 + (a + b) / 2, y0) if axis == "x" else (x0, y0 + (a + b) / 2)
                add(
                    brick(b - a, 2, 1.2, k == int(h / 1.2) - 1, seg=8) if axis == "x" else brick(2, b - a, 1.2, k == int(h / 1.2) - 1, seg=8),
                    top if top and k == int(h / 1.2) - 1 else c,
                    x,
                    y,
                    z + 1.2 * k,
                )


def house(x0, y0, w, d, et, c1, c2, roof=1, door=True):
    """tube house: narrow facade, white balconies, windows that light up"""
    he = 9.6
    for e in range(et):
        z = e * he + 0.4
        B = [(2, 4), (w - 6, w - 2)] if w >= 14 else [(2, w - 2)]
        B = [(2, 6), (w - 6, w - 2)] if w >= 14 else [(3, w - 3)]
        ph = e == 0 and door
        f = lambda u, k: any(a <= u < b for a, b in B) and (k < 6 if ph and True else 2 <= k < 6)
        wall(x0, y0, w, he, c1, "x", z, f, c2)
        wall(x0 + 1, y0 + 1, d - 1, he, c1, "y", z, top=c2)
        wall(x0 + w - 1, y0 + 1, d - 1, he, c1, "y", z, top=c2)
        for a, b in B:
            n = 6 if ph else 4
            o = add(brick(b - a, 0.5, 1.2 * n - 0.1, False), LUX if rnd.random() < 0.8 else "#9CC9EE", x0 + (a + b) / 2, y0 + 0.3, z + (0 if ph else 2.4), glass)
            add(brick(0.35, 0.7, 1.2 * n - 0.1, False), WHITE, x0 + (a + b) / 2, y0 + 0.1, z + (0 if ph else 2.4))
            add(brick(b - a + 1, 1, 0.4, False), WHITE, x0 + (a + b) / 2, y0 - 1.1, z + (1.2 * n if ph else 1.95))
        if e:
            add(brick(w - 2, 3, 0.4), c2, x0 + w / 2, y0 - 2.4, z + 0.4)
            [add(brick(0.5, 0.5, 1.6, False), WHITE, x0 + 1.5 + i, y0 - 3.5, z + 0.8) for i in range(int(w - 2))]
            add(brick(w - 2, 0.6, 0.4, False), WHITE, x0 + w / 2, y0 - 3.5, z + 2.4)
    H = et * he + 0.4
    add(brick(w, d, 0.4, False), c2, x0 + w / 2, y0 + d / 2 - 1, H - 0.4)
    if roof == 1:
        [add(brick(w - 4 * i, 2, 1.2, i == 2, seg=8), c2, x0 + w / 2, y0, H + 1.2 * i) for i in range(3) if w - 4 * i > 1]
    elif roof == 2:
        [add(brick(w + 1 - 0 * i, d - 2 * i, 1.2, True, seg=8), "#2C6FD6", x0 + w / 2, y0 + d / 2 - 1, H + 1.2 * i) for i in range(int(d / 2))]
    else:
        [add(brick(2, 2, 1.2), "#48B873" if i % 2 else WHITE, x0 + 2 + 3 * i, y0 + 2, H) for i in range(int(w / 3))]


def building(x, y, n, c, w=14, d=10):
    for k in range(n):
        add(brick(w, d, 4.7, k == n - 1, seg=8), c if k % 2 else WHITE, x, y, 4.8 * k)
        if k % 2:
            [add(brick(2.4, 0.5, 2.8, False), LUX if rnd.random() < 0.7 else "#9CC9EE", x + a, y - d / 2 - 0.1, 4.8 * k + 1, glass) for a in (-4.4, 0, 4.4)]


def boat(x, y, L=20, c=BLUE, roof="#D8A95B", v=1.0):
    g = []
    for k, (a, w) in enumerate(((L - 6, 4), (L - 3, 5), (L, 6))):
        g.append((add(brick(a, w, 1.2, k == 2, seg=8), c if k < 2 else WHITE, x, y, 0.3 + 1.2 * k), 0, 0, 0.3 + 1.2 * k))
    for i in range(3):
        g.append((add(brick(2, 5 - i * 1.4, 1.2, True, seg=8), WHITE, x + L / 2 + 0.6 * i, y, 4.0 + 0.9 * i), L / 2 + 0.6 * i, 0, 4.0 + 0.9 * i))
    for i in range(-3, 3):
        for s in (-1, 1):
            g.append((add(brick(0.7, 0.7, 3.4, False), WHITE, x + i * 2 - 1, y + s * 2.2, 3.9), i * 2 - 1, s * 2.2, 3.9))
    for k, w in enumerate((6, 4, 2)):
        g.append((add(brick(12, w, 0.9, True, seg=8), roof, x - 2, y, 7.2 + 0.9 * k), -2, 0, 7.2 + 0.9 * k))
    MOVING.append(("boat", g, x, y, v, rnd.random() * 6))


def sea(x0, x1, y0, y1, z=0.05):
    for i in range(int((x1 - x0) / 6)):
        for j in range(int((y1 - y0) / 6)):
            add(
                brick(6, 6, 0.5, False, play=0.04),
                rnd.choice(("#1E7BE0", "#2F8DEB", "#1A6FD2", "#53AEF2")),
                x0 + 6 * i + 3,
                y0 + 6 * j + 3,
                z + 0.12 * rnd.random(),
                water,
            )
    for _ in range(int((x1 - x0) * (y1 - y0) / 260)):
        add(
            brick(rnd.choice((1, 2)), 1, 0.4),
            WHITE if rnd.random() < 0.6 else SKY,
            round(rnd.uniform(x0 + 2, x1 - 2)),
            round(rnd.uniform(y0 + 2, y1 - 2)),
            z + 0.55,
        )


def street_lamp(x, y, h=14):
    for k in range(int(h / 1.2)):
        add(round_brick(0.5, 1.2, 12), NIGHT if k else WHITE, x, y, 1.2 * k + 0.4)
    add(brick(3.4, 1, 0.4), NIGHT, x, y, h + 0.3)
    [add(ball(1.6), LUX if (NIGHTS or EVENING) else "#FFFFFF", x + s * 1.5, y, h - 0.9, lum) for s in (-1, 1)]


def road(x0, x1, guard=False):
    for i in range(int((x1 - x0) / 10)):
        for y in (-29, -19):
            add(brick(10, 10, 0.4, False, play=0.03), "#AFC4DA" if (i + (y > -20)) % 2 else "#A6BCD4", x0 + 10 * i + 5, y, 0.02)
        if i % 2:
            add(brick(6, 1, 0.12, False), WHITE, x0 + 10 * i + 5, -24, 0.4)
        for y in (-34.5, -13.5):
            add(brick(10, 1, 0.8, True, seg=8), WHITE if not guard else "#EAF4FF", x0 + 10 * i + 5, y, 0.02)
        if guard:
            [add(brick(1, 1, 1.2), WHITE, x0 + 10 * i + 5, y, 0.8) for y in (-34.5, -13.5)]


# ---------- districts (X = middle of the panel)
def river(X):
    sea(X - 120, X + 120, -10, 26)
    road(X - 160, X + 130)
    for x, c in ((X - 92, SKY), (X - 66, WHITE), (X + 54, "#8CCBF6"), (X + 80, BLUE)):  # houses on stilts
        for a in range(3):
            [add(round_brick(0.8, 1.2, 12), "#8A6239", x + 2 + 8 * a, y, 1.2 * k) for y in (30, 42) for k in range(4)]
        [add(brick(10, 16, 0.4), "#C79A62", x + 5 + 10 * a - 0, 36, 4.8) for a in range(2)]
        wall(x + 1, 31, 18, 9.6, c, "x", 5.2, lambda u, k: 7 <= u < 11 and k < 6 or (2 <= u < 5 or 13 <= u < 16) and 2 <= k < 5, WHITE)
        wall(x + 2, 32, 11, 9.6, c, "y", 5.2)
        wall(x + 18, 32, 11, 9.6, c, "y", 5.2)
        for a, b, n, z in ((7, 11, 6, 0), (2, 5, 3, 2.4), (13, 16, 3, 2.4)):
            add(brick(b - a, 0.5, 1.2 * n, False), LUX, x + 1 + (a + b) / 2, 31.4, 5.2 + z, glass)
        for i in range(7):
            add(brick(22 - 0 * i, 17 - 2.4 * i, 1.2, True, seg=8), "#2C6FD6" if i % 2 else "#3F86E6", x + 10, 37, 14.8 + 1.2 * i)
        [add(brick(0.5, 0.5, 2, False), WHITE, x + 0.6 + 2 * i, 28.6, 5.2) for i in range(10)]
        add(brick(20, 0.6, 0.4, False), WHITE, x + 10, 28.6, 7.2)
    for x, y, h in (
        (X - 104, 34, 24),
        (X - 70, 48, 30),
        (X - 56, 30, 18),
        (X + 57, 48, 28),
        (X + 78, 34, 20),
        (X + 106, 40, 26),
        (X - 40, 60, 40),
        (X + 38, 62, 38),
    ):
        palm_tree(x, y, h)
    boat(X - 74, 4, 20, BLUE, v=1.0)
    boat(X + 20, 12, 18, "#2FA3B8", v=-0.8)
    boat(X + 66, 2, 20, RED, "#E9C37E", -1.0)
    for i in range(26):
        x, y = X + rnd.uniform(-60, 60), rnd.uniform(14, 25)
        add(round_brick(1.5, 0.3, 18), "#3DAA6A", x, y, 0.7)
        i % 3 or add(ball(1.6), "#F6B6CC", x, y, 1.4)
    [street_lamp(X + a, -11.2) for a in (-100, -36, 36, 100)]


def house_(X):
    road(X - 130, X + 130)
    [add(brick(10, 10, 0.4, False, play=0.03), PALE if (i + j) % 2 else "#DCEEFB", X - 115 + 10 * i, -8 + 10 * j, 0.02) for i in range(24) for j in range(3)]
    house(X - 122, 26, 18, 16, 4, "#8CCBF6", WHITE)
    house(X + 56, 24, 18, 16, 4, BLUE, WHITE, 0)
    house(X + 76, 26, 16, 16, 5, WHITE, SKY)
    house(X + 94, 25, 20, 16, 3, SKY, WHITE, 2)
    x0 = X - 100
    house(x0, 24, 44, 18, 3, WHITE, BLUE, 0, False)  # the ceremony house: red hanging, golden double happiness, columns of flowers
    for i in range(20):
        for k in range(7):
            (7 < i < 12 and k < 5) or add(brick(2, 1, 2.4, False), RED if (i + k) % 2 else "#B5121B", x0 + 3 + 2 * i, 21.6 + 0.25 * (i % 2), 0.5 + 2.4 * k)
    add(brick(42, 2, 1.2), YELLOW, x0 + 22, 21.4, 17.4)
    G = S.get("emblem")
    if G:
        h = len(G)
        w = len(G[0])
        [add(brick(0.62, 0.8, 0.62, False), YELLOW, x0 + 33 + (i - w / 2) * 0.62, 20.8, 15.6 - j * 0.62) for j in range(h) for i in range(w) if G[j][i] == "1"]
    for cx in (x0 + 16, x0 + 27):
        for k in range(70):
            a, z = rnd.random() * math.tau, rnd.uniform(0.5, 17)
            r = 1.5 + 0.9 * math.sin(z * 0.5) ** 2
            add(ball(1.6), rnd.choice((WHITE, "#F6B6CC", "#F07FA0", RED, "#F9D3E0", WHITE)), cx + r * math.cos(a), 19.6 + r * math.sin(a), z).scale = (
                rnd.uniform(0.7, 1.1),
            ) * 3
    [add(brick(4, 3, 0.3, False), "#2FA060", x0 + 19.5 + 4 * (i % 2), 16 - 3 * (i // 2), 0.5) for i in range(10)]
    for x, y, h in ((X - 46, 6, 13), (X + 46, 4, 12), (X + 88, 2, 14), (X - 112, 4, 13)):
        tree(x, y, h)
    [street_lamp(X + a, -11.2) for a in (-84, -30, 30, 84)]
    for x in range(-126, 130, 17):
        building(X + x, 66, rnd.choice((8, 10, 12, 9)), rnd.choice((SKY, BLUE, "#8CCBF6", PALE)))


def garden(X):
    road(X - 130, X + 130)
    sea(X - 130, X + 130, 72, 108)
    [
        add(brick(10, 10, 0.4, False, play=0.03), "#3E8CC8" if (i + j) % 2 else "#4A9AD6", X - 115 + 10 * i, -8 + 10 * j, 0.02)
        for i in range(24)
        for j in range(7)
    ]
    for n, (dx, dy, h) in enumerate(
        ((0, 0, 118), (-6, 0, 96), (6, 0, 84), (0, 6, 104), (-6, 6, 70), (6, 6, 62), (-12, 3, 48), (12, 3, 40))
    ):  # the tall tower by the river
        for k in range(int(h / 4.8)):
            add(brick(5.8, 5.8, 4.7, False), "#2C6FD6" if (k + n) % 3 else "#5DB4F2", X + 86 + dx, 122 + dy, 4.8 * k, glass if (k * 7 + n * 3) % 5 == 0 else pl)
    for x in range(-140, 70, 17):
        h = rnd.choice((22, 34, 28, 44))
        [
            add(brick(12, 8, 4.7, False), rnd.choice((NIGHT, "#123C8C", BLUE)) if (k + x) % 3 else LUX, X + x, 124, 4.8 * k, glass if (k + x) % 3 == 0 else pl)
            for k in range(int(h / 4.8))
        ]
    for x, y, h in ((X - 60, 30, 28), (X + 60, 32, 30), (X - 86, 44, 36), (X + 96, 38, 26), (X - 112, 24, 22), (X + 112, 22, 24)):
        palm_tree(x, y, h)
    for x, y in ((X - 98, 12), (X - 76, 4), (X - 72, 24), (X + 72, 14), (X + 92, 4), (X + 104, 20), (X - 56, 12), (X + 52, 4)):  # round tables with tablecloths
        add(round_brick(4.4, 4.2, 36), WHITE, x, y, 0.4)
        add(round_brick(4.7, 0.5, 36), WHITE, x, y, 4.6)
        add(round_brick(0.9, 1.2, 14), SKY, x, y, 5.1)
        [add(ball(1.6), YELLOW, x + a, y + b, 7).__setattr__("scale", (0.6,) * 3) for a, b in ((0, 0), (0.9, 0.5), (-0.8, 0.6))]
        for a in range(6):
            q = a * math.tau / 6
            cx, cy = x + 7 * math.cos(q), y + 7 * math.sin(q)
            add(brick(2, 2, 2.4), "#D9B27C", cx, cy, 0.4, rz=q)
            add(brick(0.5, 2, 3.4, False), "#D9B27C", cx + 0.9 * math.cos(q), cy + 0.9 * math.sin(q), 2.8, rz=q)
    garland(X, (-118, -60, 60, 118), 20, 26)
    [street_lamp(X + a, -11.2) for a in (-100, -36, 36, 100)]


def garland(X, xs, y, h):
    for x in xs:
        [add(round_brick(0.45, 1.2, 10), NIGHT, X + x, y, 1.2 * k) for k in range(int(h / 1.2))]
    for a, b in ((xs[0], xs[1]), (xs[2], xs[3])):
        for i in range(1, 14):
            u = i / 14
            add(ball(1.6), "#FFE3A6", X + a + (b - a) * u, y, h - 9 * 4 * u * (1 - u) * 0.55, lum).scale = (0.55,) * 3


def island(X):
    sea(X - 150, X + 150, -96, -36)
    sea(X - 150, X + 150, -12, 6)
    road(X - 160, X + 160, True)
    sea(X - 150, X + 150, 96, 132)
    for j in range(9):
        for i in range(24):
            x, y = X - 115 + 10 * i, 11 + 10 * j
            abs(i - 11.5) < 12 - 0.10 * (j - 4) ** 2 and add(
                brick(10, 10, 0.8 if j else 0.4, True, seg=8, play=0.03), "#F1E2BE" if j < 2 else ("#A9CF9A" if (i + j) % 2 else "#9CC58E"), x, y, 0.02
            )
    px, py = X - 74, 34
    H = 34  # round lighthouse, black and white bands
    for k in range(H):
        r = 6.2 - 1.6 * k / H
        add(round_brick(r, 1.9, 40), "#1A2233" if (k // 5) % 2 else WHITE, px, py, 1 + 1.9 * k)
    z = 1 + 1.9 * H
    add(round_brick(6.0, 0.8, 40), WHITE, px, py, z)
    [add(brick(0.4, 0.4, 2, False), "#1A2233", px + 5.6 * math.cos(a * math.tau / 16), py + 5.6 * math.sin(a * math.tau / 16), z + 0.8) for a in range(16)]
    add(round_brick(3.0, 5.0, 30), "#FFF1B8", px, py, z + 0.8, lum)
    add(round_brick(3.8, 3.4, 30, 0.5), "#C8141E", px, py, z + 5.8)
    mx, my = X + 78, 32  # white windmill with a blue roof
    for k in range(13):
        add(round_brick(7.2 - 0.16 * k, 1.9, 36), WHITE, mx, my, 1 + 1.9 * k)
    add(round_brick(6.0, 7.0, 36, 0.6), BLUE, mx, my, 1 + 1.9 * 13)
    ax = bpy.data.objects.new("wings", None)
    sc.collection.objects.link(ax)
    ax.location = (mx, my - 7.4, 25.0)
    add(round_brick(1.0, 2.4, 18), "#8A6239", mx, my - 5.6, 25.0, rot=(math.pi / 2, 0, 0))
    g = []
    for a in range(4):
        for n in range(7):
            for s in (0,) if n < 1 else (0, 1):
                o = make_object(brick(2, 0.6, 2.2, False) if s else brick(0.7, 0.7, 2.3, False), pl, (WHITE if n % 2 else SKY) if s else "#8A6239")
                o.parent = ax
                b = a * math.tau / 4
                q = 1.5 + 2.2 * n
                o.location = (q * math.sin(b) + s * 1.4 * math.cos(b), 0, q * math.cos(b) - s * 1.4 * math.sin(b))
                o.rotation_euler = (0, b, 0)
                E.append((o, None, mx, 25.0))
    MOVING.append(("wings", ax))
    for x, y, h in (
        (X - 98, 48, 20),
        (X - 58, 52, 26),
        (X - 48, 70, 30),
        (X + 52, 60, 28),
        (X + 100, 52, 22),
        (X + 60, 78, 32),
        (X - 108, 28, 15),
        (X + 108, 30, 16),
        (X, 84, 40),
        (X - 24, 88, 42),
        (X + 26, 86, 44),
    ):
        pin(x, y, h, 0.8)
    for x, y in ((X - 104, 62), (X + 88, 66), (X - 84, 74)):
        house(x, y, 16, 12, 1, WHITE, BLUE, 2)
    for i in range(18):
        x, y = X + rnd.uniform(-115, 115), rnd.uniform(12, 24)
        add(round_brick(1.0, 1.6, 14), rnd.choice((BLUE, SKY, WHITE)), x, y, 0.6)
        add(ball(1.6), rnd.choice((YELLOW, "#F6B6CC", WHITE, "#7FA8F0")), x, y, 3.0)
    boat(X - 96, -56, 18, BLUE, SKY, 1.0)
    boat(X + 60, -66, 20, WHITE, BLUE, -1.0)
    NIGHTS and garland(X, (-112, -54, 54, 112), 18, 22)
    [street_lamp(X + a, 9.0) for a in (-90, -52, 52, 94)]


QU = dict(river=river, house=house_, garden=garden, island=island, night=island, piano=garden, wishes=garden)


# ---------- stud panel
def mat_panel(photo, X):
    e = bpy.data.objects.new("repere", None)
    sc.collection.objects.link(e)
    e.location = (X, YP, ZC)
    m = plastic(photo + "?" if False else None, roughness=0.2 + 1e-6 * X, glow=0)
    nt = m.node_tree
    N = nt.nodes.new
    li = nt.links.new
    tc = N("ShaderNodeTexCoord")
    tc.object = e
    sp = N("ShaderNodeSeparateXYZ")
    li(tc.outputs["Object"], sp.inputs[0])
    cb = N("ShaderNodeCombineXYZ")
    for i, (a, w) in enumerate(((0, 96.0), (2, 54.0))):
        q = N("ShaderNodeMath")
        q.operation = "MULTIPLY_ADD"
        q.inputs[1].default_value = 1 / w
        q.inputs[2].default_value = 0.5
        li(sp.outputs[a], q.inputs[0])
        li(q.outputs[0], cb.inputs[i])
    im = N("ShaderNodeTexImage")
    im.image = bpy.data.images.load(photo, check_existing=True)
    im.extension = "EXTEND"
    li(cb.outputs[0], im.inputs[0])
    em = N("ShaderNodeEmission")
    li(im.outputs[0], em.inputs[0])
    x = N("ShaderNodeMixShader")
    oi = N("ShaderNodeObjectInfo")
    li(oi.outputs["Alpha"], x.inputs[0])
    li(em.outputs[0], x.inputs[1])
    li(node(m, "BSDF_PRINCIPLED").outputs[0], x.inputs[2])
    li(x.outputs[0], node(m, "OUTPUT_MATERIAL").inputs[0])
    return m


def frame(X, q=None):
    """the support changes with each district: sail of a junk, facade of a house, garden wall, screen on the beach"""
    q = {"night": "island", "piano": "screen", "wishes": "screen"}.get(q or Q, q or Q)
    sail, facade, is_garden = q == "river", q == "house", q == "garden"
    for k in range(18):  # back: brick bond, two blues (sail: light bands)
        for i in range(12 + k % 2):
            w = 4 if k % 2 and i in (0, 12) else 8
            add(
                brick(w, 1, 3.0, k == 17, seg=8),
                (WHITE if k % 3 else SKY) if sail else (BLUE if (i * 7 + k * 5) % 9 else "#2B7BE4"),
                X - 48 + (w / 2 if i == 0 else 8 * i + (4 if not k % 2 else (0 if i < 12 else -2))),
                YP + 1.9,
                ZC - 27 + 3 * k,
            )
    for z in (ZC - 28, ZC + 27.02):
        [add(brick(8, 3, 1.0, z > ZC, seg=8), "#A8713F" if sail else ("#3F86E6" if facade else WHITE), X - 44 + 8 * i, YP + 0.9, z) for i in range(12)]
    if sail:  # the junk: blue hull, white trim, raised bow, mast and red pennant
        for k in range(8):
            c = WHITE if k == 6 else (YELLOW if k == 7 else (BLUE if k % 2 else "#0F55B8"))
            w = 72 + 5 * k
            d = 9 + 0.9 * k
            [add(brick(8, max(4, round(d)), 1.2, k == 7, seg=8), c, X + a, YP + 2, 0.7 + 1.2 * k) for a in np.arange(-w / 2 + 4, w / 2 - 3.9, 8)]
        for s_ in (-1, 1):
            [add(brick(5, 8 - k // 2, 1.2, seg=8), "#0F55B8" if k % 2 else BLUE, X + s_ * (54 + 1.5 * k), YP + 2, 6.7 + 1.2 * k) for k in range(7)]
        [add(round_brick(1.1, 2.4, 16), "#8A5A30" if k % 2 else "#A8713F", X, YP + 4.6, 9 + 2.4 * k) for k in range(31)]
        [
            add(brick(2, 0.6, 1.2, False), RED if i % 2 else YELLOW, X + 2.2 + 2 * i, YP + 4.6, 78 + (j - 1.5) * 1.2 + 0.5 * math.sin(i * 0.8))
            for i in range(8)
            for j in range(max(1, 4 - i // 2))
        ]
        for x in (X - 48.6, X + 48.6):
            [add(brick(1.2, 1.6, 2.4, False), "#C79A62", x, YP + 0.9, ZC - 27 + 2.4 * k + 0.0) for k in range(22)]
    elif facade:  # the house: pillars with windows, red ground floor, tiered blue roof
        for s_ in (-1, 1):
            for k in range(28):
                add(brick(8, 6, 2.4, k == 27, seg=8), WHITE if k % 4 else SKY, X + s_ * 53, YP + 1.6, 0.4 + 2.4 * k)
                k % 4 == 2 and add(brick(3, 0.5, 3.4, False), LUX, X + s_ * 53, YP - 1.6, 0.4 + 2.4 * k - 0.4, glass)
        for i in range(12):
            add(brick(8, 3, 5, False), RED if i % 2 else "#B5121B", X - 44 + 8 * i, YP + 1.4, 0.4)
            add(brick(8, 3, 4.6, False), WHITE if i % 3 else SKY, X - 44 + 8 * i, YP + 1.4, 5.4)
        for x in (X - 28, X, X + 28):
            add(brick(6, 1, 8, False), "#F2C14A", x, YP - 0.6, 0.4)
        for k in range(9):
            w = 116 - 11 * k
            [
                add(brick(min(8, w), 9 - k * 0.7, 1.8, True, seg=8), "#2C6FD6" if k % 2 else "#3F86E6", X + a, YP + 2.4, ZC + 28.2 + 1.8 * k)
                for a in np.arange(-w / 2 + 4, w / 2 - 3.9, 8)
            ]
    elif is_garden:  # the garden wall: white wall in bloom, greenery and sunflowers on top
        for k in range(8):
            [add(brick(8, 4, 1.2, seg=8), WHITE if (i + k) % 4 else PALE, X - 52 + 8 * i + 4 * (k % 2), YP + 1.4, 0.4 + 1.2 * k) for i in range(13)]
        for s_ in (-1, 1):
            [add(brick(4, 4, 1.2, k == 55, seg=8), WHITE if k % 6 else SKY, X + s_ * 50.4, YP + 1.4, 0.4 + 1.2 * k) for k in range(8, 56)]
        for i in range(74):
            a = rnd.uniform(-52, 52)
            b_ = i % 5 == 0
            add(
                ball(1.6),
                YELLOW if b_ else rnd.choice(("#2FA060", "#3DB46A", "#2A8A55")),
                X + a,
                YP - 0.4 + rnd.uniform(-1, 2),
                ZC + 29.6 + rnd.uniform(0, 2.6),
            ).scale = (rnd.uniform(0.8, 1.5),) * 3
        for i in range(60):
            a = rnd.choice((-1, 1)) * rnd.uniform(48.6, 53)
            add(ball(1.6), rnd.choice(("#2FA060", "#3DB46A", WHITE, SKY)), X + a, YP - 1.4, ZC + 30 - rnd.random() ** 1.6 * 46).scale = (
                rnd.uniform(0.5, 0.95),
            ) * 3
    else:
        for x in (X - 49, X + 49):
            [add(brick(2, 3, 1.2, k == 46, seg=8), WHITE, x, YP + 0.9, ZC - 28 + 1.2 * k) for k in range(47)]
        for x in (X - 34, X + 34):
            [add(brick(4, 3, 1.2, False), WHITE if k % 2 else SKY, x, YP + 1.2, 0.4 + 1.2 * k) for k in range(8)]


PANELS, BALLS = [], []
X0 = 0.0


def panel(X):
    m = mat_panel(S["photo"], X)
    me = brick(1, 1, 1.0, seg=14, play=0.012)
    for j in range(ny):
        for i in range(nx):
            c = lin(S["colours"][ny - 1 - j][i])
            PANELS.append((make_object(me, m, "#FFFFFF", rot=(math.pi / 2, 0, 0)), X + (i + 0.5 - nx / 2), ZC + (j + 0.5 - ny / 2), c, i / nx, j / ny, rnd.random()))
    mw = plastic(S["photo"], roughness=0.16, glow=0.38 if Q == "night" else 0.42)
    bo = ball(4.4)
    for n, (u, v, r, c) in enumerate(S.get("balls") or []):
        dy = 2.4 + r * 96 * (0.75 + 0.5 * (n % 2))
        k = (D0 - dy) / D0
        s = r * 96 * k / 4.4 * (1.13 if Q == "garden" else 1.0)
        o = make_object(bo, mw, c)
        o.scale = (s,) * 3
        BALLS.append(
            (
                o,
                X + (u - 0.5) * 96 * k,
                YP - 1 - dy,
                ZC + (0.5 - v) * 54 * k,
                lin(c),
                n / len(S["balls"]),
                (rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4), rnd.random() * 6),
                u,
            )
        )


# ---------- blue table, lighting
table = plate(48, 48, seg=8)
xs = range(-9, 10) if Q != "all" else range(-5, 26)
for i in xs:
    [make_object(table, pl, BLUE, (48 * i, 48 * j, -0.0)) for j in range(-5 if Q != "all" else -9, 7)]
if Q == "all":
    for n, q in enumerate(ORDER):
        QU[q](STEP_X * n)
        frame(STEP_X * n, q)
        o = make_object(brick(96, 0.6, 54, False), mat_panel(S["panels"][q], STEP_X * n), WHITE, (STEP_X * n, YP - 0.3, ZC - 27))
        o.color[3] = 0
    for x, y, w, c, e, _ in S["title"]:
        make_object(brick(w, 1, 0.8), plastic(roughness=0.25, glow=0.46), c, (x * 4.6 + 1.5 * STEP_X, y * 4.6 - 147, e * 1.5 + 0.1)).scale = (4.6, 4.6, 1.6)
elif Q == "piano":  # giant screen + brick keyboard whose keys follow the real notes
    QU[Q](X0)
    frame(X0)
    IMG = bpy.data.images
    ME = mat_panel(S["video"] % 0, X0)
    NI = node(ME, "TEX_IMAGE")
    screen = make_object(plate(96, 54, seg=10), ME, WHITE, (X0, YP - 0.6, ZC), rot=(math.pi / 2, 0, 0))
    screen.color[3] = 0
    PIANO_KEYS = {}
    bl = [0, 2, 4, 5, 7, 9, 11]
    L0 = -42
    make_object(brick(92, 16, 2.4, False), pl, RED, (X0, 8, 3.0))
    make_object(brick(92, 5, 2.4, seg=10), pl, RED, (X0, 15.4, 5.4))
    [make_object(brick(4, 16, 4.6, True, seg=8), pl, RED, (X0 + s * 45, 8, 3.0)) for s in (-1, 1)]
    [make_object(brick(2, 2, 1.2), pl, WHITE, (X0 + x, 15.4, 7.8)) for x in range(-30, 31, 10)]
    for x in (-36, 36):
        [make_object(brick(3, 12, 0.8, False), pl, NIGHT, (X0 + x, 8, 0.4 + 0.8 * k)) for k in range(3)]
    for n in range(36):
        o, d = divmod(n, 12)
        if d in bl:
            i = o * 7 + bl.index(d)
            PIANO_KEYS[n] = (make_object(brick(4, 12, 1.6, False, play=0.10), pl, "#FBFBF6", (X0 + L0 + 4 * i + 2, 6.6, 5.4)), 5.4, lin("#FBFBF6"), lin("#3FA2F7"))
        else:
            i = o * 7 + sum(b_ < d for b_ in bl)
            PIANO_KEYS[n] = (make_object(brick(2.2, 7, 1.6, False), pl, "#10131C", (X0 + L0 + 4 * i, 9.1, 6.9)), 6.9, lin("#10131C"), lin("#1467D8"))
elif (
    Q == "wishes"
):  # the speech on the giant screen; what is said gets built in front of it. objects: [(shape, x, y, z, rotation, size, start, duration, take-off or null)]
    from brick_objects import FORMS

    QU[Q](X0)
    E[:] = [q for q in E if not (q[1] is not None and abs(q[1] - X0) < 62 and q[2] < 33 and q[3] < 60 and q[2] > -14 and q[3] > 0.5)] if False else E
    frame(X0)
    ME = mat_panel(S["video"] % 0, X0)
    NI = node(ME, "TEX_IMAGE")
    screen = make_object(plate(96, 54, seg=10), ME, WHITE, (X0, YP - 0.6, ZC), rot=(math.pi / 2, 0, 0))
    screen.color[3] = 0
    PIANO_KEYS = {}
    OBJ = []
    for fo, x, y, z, rz, ta, t0, du, take_off in S["objects"]:
        e = bpy.data.objects.new("object", None)
        sc.collection.objects.link(e)
        e.location = (X0 + x, y, z)
        e.rotation_euler = (0, 0, rz)
        e.scale = (ta,) * 3
        V_ = voxels(FORMS[fo]())
        km = max(v[2] for v in V_) + 1
        R_ = random.Random(3)
        PI = []
        for a, b_, k, w, l, c, te in V_:
            o = make_object(brick(w, l, 0.4, te, seg=8), pl, c)
            o.parent = e
            PI.append((o, a + w / 2, b_ + l / 2, k * 0.4, k / km, R_.random()))
        OBJ.append((e, PI, t0, du, take_off, (X0 + x, y, z)))
elif S.get("signboard"):  # city sign: large brick title on a blue wall, printed plate below (French text, date), mounted on two striped legs
    QU[Q](X0)
    EN = S["signboard"]
    LET = []
    ys, L_, z0, z1 = 2.0, EN["width"], 21.0, EN["height"] + 21.0
    k_ = EN["step"]
    ml = plastic(roughness=0.25, glow=EN["glow"])
    cf, cb, ct = EN["background"], EN["border"], EN["letter"]
    for s_ in (-1, 1):
        [
            LET.append((make_object(brick(5, 4, 1.2, False), pl, WHITE if k % 2 else cb), X0 + s_ * L_ * 0.33, ys + 3, 0.4 + 1.2 * k, 0.08 * k / 17))
            for k in range(18)
        ]
    for j in range(int((z1 - z0) / 4)):
        for i in range(int(L_ / 8) + j % 2):
            w = 4 if j % 2 and i in (0, int(L_ / 8)) else 8
            x = -L_ / 2 + (w / 2 if i == 0 else 8 * i + (0 if j % 2 and i < int(L_ / 8) else (4 if not j % 2 else -2)))
            LET.append(
                (
                    make_object(brick(w, 2, 4.0, False), pl, cf[0] if (i * 7 + j * 5) % 6 else cf[1]),
                    X0 + x,
                    ys + 1,
                    z0 + 4 * j,
                    0.10 + 0.22 * (0.6 * (i / 15) + 0.4 * j / 10),
                )
            )
    for i in range(int(L_ / 4)):
        [
            LET.append((make_object(brick(4, 3, 1.4, z > z0, seg=8), pl, cb), X0 - L_ / 2 + 2 + 4 * i, ys + 0.5, z, 0.30 + 0.12 * i / (L_ / 4)))
            for z in (z0 - 1.4, z0 + 4 * int((z1 - z0) / 4))
        ]
    for x, y, w, _, _, u in EN["pieces"]:
        o = make_object(brick(w, 1, 0.9, True, seg=8, play=0.03), ml, ct, rot=(math.pi / 2, 0, 0))
        o.scale = (k_,) * 3
        LET.append((o, X0 + x * k_, ys, z0 + EN["base"] + y * k_, 0.42 + 0.50 * u))
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new()
    a, b = EN["pl"][0] / 2, EN["pl"][1] / 2
    fa = bm.faces.new([bm.verts.new((x, 0, z)) for x, z in ((-a, -b), (a, -b), (a, b), (-a, b))])
    for l_, q in zip(fa.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        l_[uv].uv = q
    me = bpy.data.meshes.new("plaque_ville")
    bm.to_mesh(me)
    LET.append((make_object(me, printed(EN["plate"], EN["glow_pl"]), WHITE), X0, ys - 0.25, z0 + 2.2 + b, 0.86))
else:
    QU[Q](X0)
    frame(X0)
    panel(X0)
if NIGHTS:
    world(top="#3E74D6", bottom="#0C2A78", background="#040F38", strength=0.34, horizon="#2450B8")
    lamp((-120, -160, 200), (0, 0, 0), 0.2, 0.55, "#9FC0FF", "SUN")
elif EVENING:
    world(top="#7FA9EE", bottom="#2A58B8", background="#0F2F8A", strength=0.6, horizon="#6C9BF0")
    lamp((-160, -120, 90), (0, 0, 0), 0.12, 2.4, "#FFD9B0", "SUN")
else:
    world(top="#E6F4FF", bottom="#7DBBF0", background="#64B2EE", strength=0.80, horizon="#D6EEFF")
    lamp((-90, -130, 150), (0, 0, 0), 0.09, 3.0, "#FFF4E2", "SUN")
from convertible import auto, assemble, drive, P as CAR

if NIGHTS or EVENING:  # headlights
    for y in (-5.9, 5.9):
        l = lamp((0, 0, 0), (0, 0, -1), 1, 60000, "#FFE9BF", "SPOT")
        l.data.spot_size = 1.0
        l.data.spot_blend = 0.8
        l.parent = auto
        l.location = (-1, y, 6)
        l.rotation_euler = Vector((-1, 0, -0.18)).to_track_quat("-Z", "Y").to_euler()


# ---------- motion
def flight(K, t):
    """camera: a curve that never stops between the keys, gentle start and arrival"""
    if t <= K[0][0]:
        return K[0][1:]
    if t >= K[-1][0]:
        return K[-1][1:]
    n = next(i for i in range(len(K) - 1) if t <= K[i + 1][0])
    A, B = K[n], K[n + 1]
    h = B[0] - A[0]
    s = (t - A[0]) / h
    f = lambda k: np.array([*k[1], *k[2], k[3]], float)
    m = lambda i: 0 * f(K[i]) if i in (0, len(K) - 1) else (f(K[i + 1]) - f(K[i - 1])) / (K[i + 1][0] - K[i - 1][0])
    v = (2 * s**3 - 3 * s * s + 1) * f(A) + (s**3 - 2 * s * s + s) * h * m(n) + (-2 * s**3 + 3 * s * s) * f(B) + (s**3 - s * s) * h * m(n + 1)
    return Vector(v[:3]), Vector(v[3:6]), float(v[6])


cam.data.dof.use_dof = True
tt = S.get("t", {})
END = (Vector((X0, YP - 1 - D0, ZC)), Vector((X0, YP, ZC)), F0)
if Q in ("piano", "wishes"):
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]]
elif S.get("signboard"):
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]]
elif Q != "all":
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]] + [(tt["dive"], *END)]
else:
    X9 = 3 * STEP_X
    K = [
        (0, (X9, YP - 0.6 - D0, ZC), (X9, YP, ZC), F0),
        (S["waiting"], (X9, YP - 0.6 - D0, ZC), (X9, YP, ZC), F0),
        (S["waiting"] + 2.6, (X9 - 40, -190, 66), (X9 - 20, 0, 36), 42),
        (T - 1.6, (1.5 * STEP_X - 12, -560, 332), (1.5 * STEP_X, -28, 0), 27),
        (T, (1.5 * STEP_X, -580, 345), (1.5 * STEP_X, -30, 0), 27),
    ]
XS = X0 - 66 if Q != "all" else 0
DONE = set()
PD = [(o, x, y, z, max(0, math.hypot((x if x is not None else X0) - XS, (y + 24) * 1.1) / 190), rnd.random()) for o, x, y, z in E]


def delay(i, j, r):
    if Q == "river":
        return j * 0.84 + 0.10 * abs(i - 0.5) + 0.06 * r  # the sail is hoisted
    if Q == "house":
        return j * 0.55 + 0.20 * (0.5 + 0.5 * math.sin(i * 9)) * 0.9 + 0.25 * r  # downpour: the pieces pile up from the bottom to the top
    if Q == "garden":
        return min(1, math.hypot((i - 0.5) * 1.5, j - 0.45) / 0.95) * 0.92 + 0.08 * r  # a wave starts from the center, each piece flips over
    if Q == "night":
        return min(
            1, (math.hypot((i - 0.5) * 1.5, j - 0.5) / 0.92) * 0.62 + ((math.atan2(j - 0.5, (i - 0.5) * 1.7) / math.tau) % 1) * 0.30 + 0.08 * r
        )  # spiral
    return i * 0.62 + j * 0.30 + 0.08 * r  # burst from left to right


def arrival(x, z, i, j, r, u, k):
    u = min(1, max(0, u))
    P2 = math.pi / 2
    if Q == "river":
        return (
            (x + 5 * k * math.sin(i * 14 + 5 * k), YP - 9 * math.sin(math.pi * u) * (0.4 + r), z - (z - 9) * k**1.2),
            (P2 + 1.6 * k, 2.2 * k * (r - 0.5), 0),
        ), 0
    if Q == "house":
        e = min(1, u / 0.86)
        h = (1 - e * e) if u < 0.86 else 0.02 * math.sin((u - 0.86) / 0.14 * math.pi)
        return ((x + 7 * h * (r - 0.5), YP - 5 * h * r, z + (74 - z * 0.5) * h), (P2 + 5 * h * (r - 0.5), 4 * h * (r - 0.5), 0)), 0
    if Q == "garden":
        return ((x, YP - 3.2 * math.sin(math.pi * u), z), (P2, math.pi * 0, math.pi * k)), min(1, k * 1.7)
    if Q == "night":
        a = 2.4 * k
        dx, dz = x - X0, z - ZC
        g = 1 + 1.1 * k
        return (
            (X0 + g * (dx * math.cos(a) - dz * math.sin(a)), YP - 46 * k, max(1, ZC + g * (dx * math.sin(a) + dz * math.cos(a)))),
            (P2 + 2 * k, 0, 3 * k * (r - 0.5)),
        ), 0
    return (
        (x - 26 * k * (1.2 - i), YP - 30 * math.sin(math.pi * u) * 0.55 - 1.4 * k, z - (z + 2) * k**1.4 + 5 * k * r),
        (P2 + 2.6 * k, 0, 1.2 * k * (r - 0.5)),
    ), 0


STATE = {}


def spawn(o, x, y, z, u, h, vx, vy):
    """the brick bursts out of the table in an arc, overshoots, snaps in with a small bounce"""
    if u <= 0:
        hide(o, True)
        return
    hide(o, False)
    if u >= 1:
        o.location = (x, y, z)
        return
    a = min(1, u / 0.8)
    e = a * a * (3 - 2 * a)
    q = 1 - e
    o.location = (x + vx * q, y + vy * q, -1.5 + (z + 1.5) * e + h * 4 * a * (1 - a) * 0.9 + (0.16 * math.sin((u - 0.8) / 0.2 * math.pi) if u > 0.8 else 0))


def update_piano(t):
    p, c, f = flight(K, t)
    aim(p, c, f)
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    cam.data.dof.aperture_fstop = 0.12
    i = int(t * FPS + 0.5)
    for n, (o, x, y, z) in enumerate(E):
        if n not in DONE and x is not None:
            o.location = (x, y, z)
            DONE.add(n)
    im = bpy.data.images.load(S["video"] % min(i, S["nv"] - 1))
    old = NI.image
    NI.image = im
    old and bpy.data.images.remove(old)
    N_ = S["notes"][min(i, len(S["notes"]) - 1)] if Q == "piano" else None
    for n, (o, z, a, b_) in PIANO_KEYS.items():
        v = N_[n]
        o.location.z = z - 0.75 * v
        o.color = (*[a[k] + (b_[k] - a[k]) * v for k in range(3)], 1)
    if Q == "wishes":
        for e, PI, t0, du, take_off, here in OBJ:
            for o, x, y, z, k, r in PI:
                u = (t - t0 - (du - 0.5) * (0.86 * k + 0.14 * r)) / 0.5
                hide(o, u <= 0)
                if u > 0 and o.name not in DONE:
                    if u >= 1:
                        DONE.add(o.name)
                    q = max(0, 1 - u) ** 2
                    o.location = (x + (r - 0.5) * 26 * q, y - 14 * q * r, z + 16 * q * (0.4 + r) if u < 1 else z)
                    o.rotation_euler = (3 * q * (r - 0.5), 4 * q * (r - 0.5), 5 * q * (r - 0.5))
            if take_off is not None:  # take-off: rolls, noses up, climbs and leaves on the right
                a = max(0, t - take_off)
                e.location = (
                    here[0] + 14 * a * a + 5 * a,
                    here[1] - 3 * a * a,
                    here[2] + 9 * max(0, a - 0.35) ** 2 + 0.5 * math.sin(t * 3) * smooth((t - t0 - du) / 0.4) * (a == 0),
                )
                e.rotation_euler[1] = -0.30 * smooth(a / 0.9)
    auto.rotation_euler = (0, 0, math.pi)
    auto.location = (XS - 10, -24, 0.42)
    bpy.context.view_layer.update()
    drive(0)
    assemble(0, 0, 0)


def update_sign(t):
    a, b = S["written"]
    update(t)
    for n, (o, x, y, z, u) in enumerate(LET):
        if ("L", n) in DONE:
            continue
        q = (t - a - (b - a - 0.5) * u) / 0.5
        hide(o, q <= 0)
        k = settle(q)
        o.location = (x, y - 16 * k * (1 - 0.5 * k), z + 26 * k)
        if q >= 1:
            DONE.add(("L", n))


def update(t):
    p, c, f = flight(K, t)
    aim(p, c, f)
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    n = smooth((t - tt.get("dive", 1e9) + 1.6) / 1.2) if Q != "all" else 0
    cam.data.dof.aperture_fstop = S.get("blur", 0.035) * (1 + 60 * n)
    if Q != "all":
        a = min(1, max(0, t / tt["drives"]))
        s = 1 - (1 - a) ** 2.3
        auto.rotation_euler = (0, 0, math.pi)
        auto.location = (X0 + S.get("stop", -49) - 118 * (1 - s), -24, 0.42)
        bpy.context.view_layer.update()
        drive(t)
        assemble(t, 0, 0)
        b0, b1 = tt["building"]
        for n, (o, x, y, z, d, r) in enumerate(PD):
            if n in DONE:
                continue
            on_road = z < 0.5 and -36 < (y if x is not None else 0) < -12
            u = (t - (b0 + (b1 - b0 - 0.7) * min(1, d * 0.86 + (z or 0) * 0.0022 + 0.05 * r))) / 0.7
            if on_road and x is not None:
                u = (t + 0.9 - max(0, (x - (XS - 100)) / 150) * tt["drives"] * 0.8) / 0.55
            if x is None:
                hide(o, u <= 0)
                o.scale = (max(0.01, min(1, u)),) * 3
            else:
                spawn(o, x, y, z, u, 7 + 7 * r, (r - 0.5) * 14, -6 * r)
            if u >= 1:
                DONE.add(n)
        p0, p1 = tt["panel"]
        n0, n1 = tt["sharp"]
        fl = smooth((t - tt["dive"] + 0.3) / 0.3)
        for o, x, z, c, i, j, r in PANELS:
            u = (t - p0 - (p1 - p0 - 0.75) * delay(i, j, r)) / 0.75
            k = 1 - smooth(u) if u < 1 else 0
            hide(o, u <= 0)
            et = STATE.get(o.name, -1)
            if u <= 0:
                continue
            q = smooth((t - n0 - (n1 - n0 - 0.5) * (i * 0.7 + (1 - j) * 0.3)) / 0.5)
            if et == (q, k):
                continue
            STATE[o.name] = (q, k)
            (o.location, o.rotation_euler), f_ = arrival(x, z, i, j, r, u, max(0, k))
            o.color = (*(c if f_ <= 0 else [a_ + (b_ - a_) * f_ for a_, b_ in zip(c, lin(BLUE))]), 1 - q)
        for o, x, y, z, c, q, e, u_ in BALLS:
            g0, g1 = tt["balls"]
            u = (t - g0 - (g1 - g0 - 0.65) * q) / 0.65
            k = settle(u)
            hide(o, u <= 0)
            o.location = (x, y - 26 * k, z + 10 * k)
            o.rotation_euler = (e[0] + 2 * max(0, k), e[1], e[2])
            o.color = (*c, 1 - smooth((t - tt["dive"] + 0.25 - 0.35 * u_) / 0.75))
    else:
        s = smooth((t - S["waiting"] - 1) / (T - S["waiting"] - 1)) * 0.9 + 0.05
        auto.rotation_euler = (0, 0, math.pi)
        auto.location = (STEP_X * (1.0 + 1.6 * s), -24, 0.42)
        bpy.context.view_layer.update()
        drive(t)
        assemble(t, 0, 0)
    for b in MOVING:
        if b[0] == "wings":
            b[1].rotation_euler = (0, 0.5 * t, 0)
        else:
            _, g, x, y, v, ph = b
            if Q == "all" or t > tt["building"][1]:
                w = 0.35 * math.sin(t * 1.5 + ph)
                dx = v * 1.6 * (t - (0 if Q == "all" else tt["building"][1]))
                for o, a, d, z in g:
                    o.location = (x + dx + a, y + d, z + 0.18 * math.sin(t * 1.5 + ph) + a * 0.012 * w)


render(update_sign if S.get("signboard") else update_piano if Q in ("piano", "wishes") else update)
