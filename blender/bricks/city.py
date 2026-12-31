"""city.py: THE CITY THAT BUILDS ITSELF. A single brick world on a blue table; the convertible arrives, the bricks burst out in a wave and build the district, a panel of
studs composes the photo, the camera moves into it until it fills the frame (exact on-screen match).
Usage: blender -b -P city.py -- scenario.json out_dir i0 i1 W H samples [--refaire]   (arguments read by brick_toolbox)
Scenario S = {quartier (district): fleuve | maison | jardin | ile | nuit | tout, photo, couleurs[ny][nx], nx, ny, boules: [(u, v, radius/width, color)],
signe: grid of the double-happiness sign, duree, t: {roule, batir: [start, end], panneau: [start, end], net: [start, end], boules: [start, end], plonge}, panneaux: {district: photo} (overall view), titre: pieces}
The districts "piano" and "voeux" and the key "enseigne" have their own branch further down (see the comments there)."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

Q, T = S["quartier"], S["duree"]
NUITS = Q in ("nuit", "tout")
SOIR = Q in ("jardin", "piano", "voeux")
ORDRE = ["fleuve", "maison", "jardin", "ile"]
PASX = 250.0
YP = 34.0
F0 = 50.0
nx, ny = S.get("nx", 96), S.get("ny", 54)
D0 = 96 * F0 / 36
ZC = 38.0
rnd = random.Random(12)
pl = plastique(rug=0.22)
mat_ = pl


def usure(m):  # real plastic: micro-scratches, uneven gloss
    nt = m.node_tree
    N = nt.nodes.new
    b = noeud(m, "BSDF_PRINCIPLED")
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


usure(pl)
eau = plastique(rug=0.08, clair=0.28)
vit = plastique(rug=0.06, lueur=2.0 if NUITS else (1.6 if SOIR else 0.12))
lum = plastique(rug=0.3, lueur=3.2 if NUITS else (2.4 if SOIR else 0.25))
LUX = "#FFD98C" if (NUITS or SOIR) else "#D9EEFF"
# ---------- set pieces: [(object, x, y, z, z rotation, district)]
E = []
BOUGE = []


def add(me, c, x, y, z, m=None, rz=0.0, rot=None):
    o = objet(me, m or pl, c, (x, y, z), rot=rot or ((0, 0, rz) if rz else None))
    E.append((o, x, y, z))
    return o


_R = {}


def rond(r, h, seg=28, haut=None):
    k = (r, h, haut)
    if k not in _R:
        r2 = haut if haut is not None else r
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
        _R[k] = fini(bm, "rond")
    return _R[k]


from brick_toolbox import _tenon as _t0, _boite


def _t(bm, x, y, z):
    _t0(bm, x, y, z, 10)


def _feuille(L=9.0, l=1.5, tombe=3.4, n=6):
    k = ("f", L)
    if k in _R:
        return _R[k]
    bm = bmesh.new()
    P = []
    for i in range(n + 1):
        u = i / n
        x = L * u
        z = 1.3 * math.sin(u * 2.2) - tombe * u**2.2
        w = l * math.sin(math.pi * min(1, 0.12 + u * 0.88)) ** 0.6 * (1.12 if i % 2 else 0.86)
        P.append([bm.verts.new((x, s * w * q, z + dz - 0.25 * abs(s))) for dz in (0, 0.22) for s, q in ((-1, 1), (0, 1), (1, 1))])
    for a, b in zip(P, P[1:]):
        for i, j in ((3, 4), (4, 5)):
            bm.faces.new((a[i], b[i], b[j], a[j]))
        for i, j in ((0, 1), (1, 2)):
            bm.faces.new((a[j], b[j], b[i], a[i]))
        bm.faces.new((a[0], b[0], b[3], a[3]))
        bm.faces.new((a[5], b[5], b[2], a[2]))
    _R[k] = fini(bm, "feuille")
    return _R[k]


def palmier(x, y, h=20, pen=0.10, z=0):
    a = rnd.random() * math.tau
    for k in range(int(h / 1.2)):
        dx = pen * k * k * 0.055
        add(rond(0.95 if k % 2 else 0.82, 1.2, 14), "#A87B4C" if k % 2 else "#94693E", x + dx * math.cos(a), y + dx * math.sin(a), z + 1.2 * k)
    k = int(h / 1.2)
    dx = pen * k * k * 0.055
    X, Y = x + dx * math.cos(a), y + dx * math.sin(a)
    for n in range(9):
        add(_feuille(), "#2FA060" if n % 2 else "#48B873", X, Y, z + 1.2 * k + 0.2, rz=a + n * math.tau / 9 + 0.1)
    for n in range(3):
        add(boule(1.6), "#C9A24D", X + 1.1 * math.cos(a + n * 2.1), Y + 1.1 * math.sin(a + n * 2.1), z + 1.2 * k - 1.0).scale = (0.6,) * 3


def arbre(x, y, h=10, r=4.6, c="#3AA765"):
    for k in range(int(h / 1.2)):
        add(rond(0.95, 1.2, 14), "#8A6239", x, y, 1.2 * k)
    add(boule(5.6), c, x, y, h + r * 0.62).scale = (r / 5.6, r / 5.6, r / 5.6 * 0.9)


def pin(x, y, h=22, z=0):
    a = rnd.uniform(-0.6, 0.6)
    for k in range(int(h / 1.2)):
        add(rond(0.95, 1.2, 14), "#7A5434", x + a * k * 0.10, y, z + 1.2 * k)
    for dx, dy, dz, r in ((0, 0, 0, 7), (-4, 1, -1.5, 4.6), (4.2, -1, -1.0, 5), (1, 3, 1.5, 4.5)):
        add(boule(5.6), rnd.choice(("#1F7F5C", "#2A8F68", "#23755A")), x + a * h / 12 + dx, y + dy, z + h + dz).scale = (r / 5.6, r / 5.6, r / 5.6 * 0.55)


def mur(x0, y0, w, h, c, axe="x", z=0, ouvert=lambda u, k: False, haut=None):
    """wall in cross bond, bricks of 4; ouvert(u, row) = hole"""
    for k in range(int(h / 1.2)):
        u = -2 * (k % 2)
        while u < w:
            a, b = max(0, u), min(w, u + 4)
            u += 4
            if b - a < 1:
                continue
            segs = (
                [(a, b)]
                if not any(ouvert(v + 0.5, k) for v in range(int(a), int(b)))
                else [(v, v + 1) for v in range(int(a), int(b)) if not ouvert(v + 0.5, k)]
            )
            for a, b in segs:
                x, y = (x0 + (a + b) / 2, y0) if axe == "x" else (x0, y0 + (a + b) / 2)
                add(
                    brique(b - a, 2, 1.2, k == int(h / 1.2) - 1, seg=8) if axe == "x" else brique(2, b - a, 1.2, k == int(h / 1.2) - 1, seg=8),
                    haut if haut and k == int(h / 1.2) - 1 else c,
                    x,
                    y,
                    z + 1.2 * k,
                )


def maison(x0, y0, w, d, et, c1, c2, toit=1, porte=True):
    """tube house: narrow facade, white balconies, windows that light up"""
    he = 9.6
    for e in range(et):
        z = e * he + 0.4
        B = [(2, 4), (w - 6, w - 2)] if w >= 14 else [(2, w - 2)]
        B = [(2, 6), (w - 6, w - 2)] if w >= 14 else [(3, w - 3)]
        ph = e == 0 and porte
        f = lambda u, k: any(a <= u < b for a, b in B) and (k < 6 if ph and True else 2 <= k < 6)
        mur(x0, y0, w, he, c1, "x", z, f, c2)
        mur(x0 + 1, y0 + 1, d - 1, he, c1, "y", z, haut=c2)
        mur(x0 + w - 1, y0 + 1, d - 1, he, c1, "y", z, haut=c2)
        for a, b in B:
            n = 6 if ph else 4
            o = add(brique(b - a, 0.5, 1.2 * n - 0.1, False), LUX if rnd.random() < 0.8 else "#9CC9EE", x0 + (a + b) / 2, y0 + 0.3, z + (0 if ph else 2.4), vit)
            add(brique(0.35, 0.7, 1.2 * n - 0.1, False), BLANC, x0 + (a + b) / 2, y0 + 0.1, z + (0 if ph else 2.4))
            add(brique(b - a + 1, 1, 0.4, False), BLANC, x0 + (a + b) / 2, y0 - 1.1, z + (1.2 * n if ph else 1.95))
        if e:
            add(brique(w - 2, 3, 0.4), c2, x0 + w / 2, y0 - 2.4, z + 0.4)
            [add(brique(0.5, 0.5, 1.6, False), BLANC, x0 + 1.5 + i, y0 - 3.5, z + 0.8) for i in range(int(w - 2))]
            add(brique(w - 2, 0.6, 0.4, False), BLANC, x0 + w / 2, y0 - 3.5, z + 2.4)
    H = et * he + 0.4
    add(brique(w, d, 0.4, False), c2, x0 + w / 2, y0 + d / 2 - 1, H - 0.4)
    if toit == 1:
        [add(brique(w - 4 * i, 2, 1.2, i == 2, seg=8), c2, x0 + w / 2, y0, H + 1.2 * i) for i in range(3) if w - 4 * i > 1]
    elif toit == 2:
        [add(brique(w + 1 - 0 * i, d - 2 * i, 1.2, True, seg=8), "#2C6FD6", x0 + w / 2, y0 + d / 2 - 1, H + 1.2 * i) for i in range(int(d / 2))]
    else:
        [add(brique(2, 2, 1.2), "#48B873" if i % 2 else BLANC, x0 + 2 + 3 * i, y0 + 2, H) for i in range(int(w / 3))]


def immeuble(x, y, n, c, w=14, d=10):
    for k in range(n):
        add(brique(w, d, 4.7, k == n - 1, seg=8), c if k % 2 else BLANC, x, y, 4.8 * k)
        if k % 2:
            [add(brique(2.4, 0.5, 2.8, False), LUX if rnd.random() < 0.7 else "#9CC9EE", x + a, y - d / 2 - 0.1, 4.8 * k + 1, vit) for a in (-4.4, 0, 4.4)]


def bateau(x, y, L=20, c=BLEU, toit="#D8A95B", v=1.0):
    g = []
    for k, (a, w) in enumerate(((L - 6, 4), (L - 3, 5), (L, 6))):
        g.append((add(brique(a, w, 1.2, k == 2, seg=8), c if k < 2 else BLANC, x, y, 0.3 + 1.2 * k), 0, 0, 0.3 + 1.2 * k))
    for i in range(3):
        g.append((add(brique(2, 5 - i * 1.4, 1.2, True, seg=8), BLANC, x + L / 2 + 0.6 * i, y, 4.0 + 0.9 * i), L / 2 + 0.6 * i, 0, 4.0 + 0.9 * i))
    for i in range(-3, 3):
        for s in (-1, 1):
            g.append((add(brique(0.7, 0.7, 3.4, False), BLANC, x + i * 2 - 1, y + s * 2.2, 3.9), i * 2 - 1, s * 2.2, 3.9))
    for k, w in enumerate((6, 4, 2)):
        g.append((add(brique(12, w, 0.9, True, seg=8), toit, x - 2, y, 7.2 + 0.9 * k), -2, 0, 7.2 + 0.9 * k))
    BOUGE.append(("bateau", g, x, y, v, rnd.random() * 6))


def mer(x0, x1, y0, y1, z=0.05):
    for i in range(int((x1 - x0) / 6)):
        for j in range(int((y1 - y0) / 6)):
            add(
                brique(6, 6, 0.5, False, jeu=0.04),
                rnd.choice(("#1E7BE0", "#2F8DEB", "#1A6FD2", "#53AEF2")),
                x0 + 6 * i + 3,
                y0 + 6 * j + 3,
                z + 0.12 * rnd.random(),
                eau,
            )
    for _ in range(int((x1 - x0) * (y1 - y0) / 260)):
        add(
            brique(rnd.choice((1, 2)), 1, 0.4),
            BLANC if rnd.random() < 0.6 else CIEL,
            round(rnd.uniform(x0 + 2, x1 - 2)),
            round(rnd.uniform(y0 + 2, y1 - 2)),
            z + 0.55,
        )


def lampadaire(x, y, h=14):
    for k in range(int(h / 1.2)):
        add(rond(0.5, 1.2, 12), NUIT if k else BLANC, x, y, 1.2 * k + 0.4)
    add(brique(3.4, 1, 0.4), NUIT, x, y, h + 0.3)
    [add(boule(1.6), LUX if (NUITS or SOIR) else "#FFFFFF", x + s * 1.5, y, h - 0.9, lum) for s in (-1, 1)]


def route(x0, x1, garde=False):
    for i in range(int((x1 - x0) / 10)):
        for y in (-29, -19):
            add(brique(10, 10, 0.4, False, jeu=0.03), "#AFC4DA" if (i + (y > -20)) % 2 else "#A6BCD4", x0 + 10 * i + 5, y, 0.02)
        if i % 2:
            add(brique(6, 1, 0.12, False), BLANC, x0 + 10 * i + 5, -24, 0.4)
        for y in (-34.5, -13.5):
            add(brique(10, 1, 0.8, True, seg=8), BLANC if not garde else "#EAF4FF", x0 + 10 * i + 5, y, 0.02)
        if garde:
            [add(brique(1, 1, 1.2), BLANC, x0 + 10 * i + 5, y, 0.8) for y in (-34.5, -13.5)]


# ---------- districts (X = middle of the panel)
def fleuve(X):
    mer(X - 120, X + 120, -10, 26)
    route(X - 160, X + 130)
    for x, c in ((X - 92, CIEL), (X - 66, BLANC), (X + 54, "#8CCBF6"), (X + 80, BLEU)):  # houses on stilts
        for a in range(3):
            [add(rond(0.8, 1.2, 12), "#8A6239", x + 2 + 8 * a, y, 1.2 * k) for y in (30, 42) for k in range(4)]
        [add(brique(10, 16, 0.4), "#C79A62", x + 5 + 10 * a - 0, 36, 4.8) for a in range(2)]
        mur(x + 1, 31, 18, 9.6, c, "x", 5.2, lambda u, k: 7 <= u < 11 and k < 6 or (2 <= u < 5 or 13 <= u < 16) and 2 <= k < 5, BLANC)
        mur(x + 2, 32, 11, 9.6, c, "y", 5.2)
        mur(x + 18, 32, 11, 9.6, c, "y", 5.2)
        for a, b, n, z in ((7, 11, 6, 0), (2, 5, 3, 2.4), (13, 16, 3, 2.4)):
            add(brique(b - a, 0.5, 1.2 * n, False), LUX, x + 1 + (a + b) / 2, 31.4, 5.2 + z, vit)
        for i in range(7):
            add(brique(22 - 0 * i, 17 - 2.4 * i, 1.2, True, seg=8), "#2C6FD6" if i % 2 else "#3F86E6", x + 10, 37, 14.8 + 1.2 * i)
        [add(brique(0.5, 0.5, 2, False), BLANC, x + 0.6 + 2 * i, 28.6, 5.2) for i in range(10)]
        add(brique(20, 0.6, 0.4, False), BLANC, x + 10, 28.6, 7.2)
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
        palmier(x, y, h)
    bateau(X - 74, 4, 20, BLEU, v=1.0)
    bateau(X + 20, 12, 18, "#2FA3B8", v=-0.8)
    bateau(X + 66, 2, 20, ROUGE, "#E9C37E", -1.0)
    for i in range(26):
        x, y = X + rnd.uniform(-60, 60), rnd.uniform(14, 25)
        add(rond(1.5, 0.3, 18), "#3DAA6A", x, y, 0.7)
        i % 3 or add(boule(1.6), "#F6B6CC", x, y, 1.4)
    [lampadaire(X + a, -11.2) for a in (-100, -36, 36, 100)]


def maison_(X):
    route(X - 130, X + 130)
    [add(brique(10, 10, 0.4, False, jeu=0.03), PALE if (i + j) % 2 else "#DCEEFB", X - 115 + 10 * i, -8 + 10 * j, 0.02) for i in range(24) for j in range(3)]
    maison(X - 122, 26, 18, 16, 4, "#8CCBF6", BLANC)
    maison(X + 56, 24, 18, 16, 4, BLEU, BLANC, 0)
    maison(X + 76, 26, 16, 16, 5, BLANC, CIEL)
    maison(X + 94, 25, 20, 16, 3, CIEL, BLANC, 2)
    x0 = X - 100
    maison(x0, 24, 44, 18, 3, BLANC, BLEU, 0, False)  # the ceremony house: red hanging, golden double happiness, columns of flowers
    for i in range(20):
        for k in range(7):
            (7 < i < 12 and k < 5) or add(brique(2, 1, 2.4, False), ROUGE if (i + k) % 2 else "#B5121B", x0 + 3 + 2 * i, 21.6 + 0.25 * (i % 2), 0.5 + 2.4 * k)
    add(brique(42, 2, 1.2), JAUNE, x0 + 22, 21.4, 17.4)
    G = S.get("signe")
    if G:
        h = len(G)
        w = len(G[0])
        [add(brique(0.62, 0.8, 0.62, False), JAUNE, x0 + 33 + (i - w / 2) * 0.62, 20.8, 15.6 - j * 0.62) for j in range(h) for i in range(w) if G[j][i] == "1"]
    for cx in (x0 + 16, x0 + 27):
        for k in range(70):
            a, z = rnd.random() * math.tau, rnd.uniform(0.5, 17)
            r = 1.5 + 0.9 * math.sin(z * 0.5) ** 2
            add(boule(1.6), rnd.choice((BLANC, "#F6B6CC", "#F07FA0", ROUGE, "#F9D3E0", BLANC)), cx + r * math.cos(a), 19.6 + r * math.sin(a), z).scale = (
                rnd.uniform(0.7, 1.1),
            ) * 3
    [add(brique(4, 3, 0.3, False), "#2FA060", x0 + 19.5 + 4 * (i % 2), 16 - 3 * (i // 2), 0.5) for i in range(10)]
    for x, y, h in ((X - 46, 6, 13), (X + 46, 4, 12), (X + 88, 2, 14), (X - 112, 4, 13)):
        arbre(x, y, h)
    [lampadaire(X + a, -11.2) for a in (-84, -30, 30, 84)]
    for x in range(-126, 130, 17):
        immeuble(X + x, 66, rnd.choice((8, 10, 12, 9)), rnd.choice((CIEL, BLEU, "#8CCBF6", PALE)))


def jardin(X):
    route(X - 130, X + 130)
    mer(X - 130, X + 130, 72, 108)
    [
        add(brique(10, 10, 0.4, False, jeu=0.03), "#3E8CC8" if (i + j) % 2 else "#4A9AD6", X - 115 + 10 * i, -8 + 10 * j, 0.02)
        for i in range(24)
        for j in range(7)
    ]
    for n, (dx, dy, h) in enumerate(
        ((0, 0, 118), (-6, 0, 96), (6, 0, 84), (0, 6, 104), (-6, 6, 70), (6, 6, 62), (-12, 3, 48), (12, 3, 40))
    ):  # the tall tower by the river
        for k in range(int(h / 4.8)):
            add(brique(5.8, 5.8, 4.7, False), "#2C6FD6" if (k + n) % 3 else "#5DB4F2", X + 86 + dx, 122 + dy, 4.8 * k, vit if (k * 7 + n * 3) % 5 == 0 else pl)
    for x in range(-140, 70, 17):
        h = rnd.choice((22, 34, 28, 44))
        [
            add(brique(12, 8, 4.7, False), rnd.choice((NUIT, "#123C8C", BLEU)) if (k + x) % 3 else LUX, X + x, 124, 4.8 * k, vit if (k + x) % 3 == 0 else pl)
            for k in range(int(h / 4.8))
        ]
    for x, y, h in ((X - 60, 30, 28), (X + 60, 32, 30), (X - 86, 44, 36), (X + 96, 38, 26), (X - 112, 24, 22), (X + 112, 22, 24)):
        palmier(x, y, h)
    for x, y in ((X - 98, 12), (X - 76, 4), (X - 72, 24), (X + 72, 14), (X + 92, 4), (X + 104, 20), (X - 56, 12), (X + 52, 4)):  # round tables with tablecloths
        add(rond(4.4, 4.2, 36), BLANC, x, y, 0.4)
        add(rond(4.7, 0.5, 36), BLANC, x, y, 4.6)
        add(rond(0.9, 1.2, 14), CIEL, x, y, 5.1)
        [add(boule(1.6), JAUNE, x + a, y + b, 7).__setattr__("scale", (0.6,) * 3) for a, b in ((0, 0), (0.9, 0.5), (-0.8, 0.6))]
        for a in range(6):
            q = a * math.tau / 6
            cx, cy = x + 7 * math.cos(q), y + 7 * math.sin(q)
            add(brique(2, 2, 2.4), "#D9B27C", cx, cy, 0.4, rz=q)
            add(brique(0.5, 2, 3.4, False), "#D9B27C", cx + 0.9 * math.cos(q), cy + 0.9 * math.sin(q), 2.8, rz=q)
    guirlande(X, (-118, -60, 60, 118), 20, 26)
    [lampadaire(X + a, -11.2) for a in (-100, -36, 36, 100)]


def guirlande(X, xs, y, h):
    for x in xs:
        [add(rond(0.45, 1.2, 10), NUIT, X + x, y, 1.2 * k) for k in range(int(h / 1.2))]
    for a, b in ((xs[0], xs[1]), (xs[2], xs[3])):
        for i in range(1, 14):
            u = i / 14
            add(boule(1.6), "#FFE3A6", X + a + (b - a) * u, y, h - 9 * 4 * u * (1 - u) * 0.55, lum).scale = (0.55,) * 3


def ile(X):
    mer(X - 150, X + 150, -96, -36)
    mer(X - 150, X + 150, -12, 6)
    route(X - 160, X + 160, True)
    mer(X - 150, X + 150, 96, 132)
    for j in range(9):
        for i in range(24):
            x, y = X - 115 + 10 * i, 11 + 10 * j
            abs(i - 11.5) < 12 - 0.10 * (j - 4) ** 2 and add(
                brique(10, 10, 0.8 if j else 0.4, True, seg=8, jeu=0.03), "#F1E2BE" if j < 2 else ("#A9CF9A" if (i + j) % 2 else "#9CC58E"), x, y, 0.02
            )
    px, py = X - 74, 34
    H = 34  # round lighthouse, black and white bands
    for k in range(H):
        r = 6.2 - 1.6 * k / H
        add(rond(r, 1.9, 40), "#1A2233" if (k // 5) % 2 else BLANC, px, py, 1 + 1.9 * k)
    z = 1 + 1.9 * H
    add(rond(6.0, 0.8, 40), BLANC, px, py, z)
    [add(brique(0.4, 0.4, 2, False), "#1A2233", px + 5.6 * math.cos(a * math.tau / 16), py + 5.6 * math.sin(a * math.tau / 16), z + 0.8) for a in range(16)]
    add(rond(3.0, 5.0, 30), "#FFF1B8", px, py, z + 0.8, lum)
    add(rond(3.8, 3.4, 30, 0.5), "#C8141E", px, py, z + 5.8)
    mx, my = X + 78, 32  # white windmill with a blue roof
    for k in range(13):
        add(rond(7.2 - 0.16 * k, 1.9, 36), BLANC, mx, my, 1 + 1.9 * k)
    add(rond(6.0, 7.0, 36, 0.6), BLEU, mx, my, 1 + 1.9 * 13)
    ax = bpy.data.objects.new("ailes", None)
    sc.collection.objects.link(ax)
    ax.location = (mx, my - 7.4, 25.0)
    add(rond(1.0, 2.4, 18), "#8A6239", mx, my - 5.6, 25.0, rot=(math.pi / 2, 0, 0))
    g = []
    for a in range(4):
        for n in range(7):
            for s in (0,) if n < 1 else (0, 1):
                o = objet(brique(2, 0.6, 2.2, False) if s else brique(0.7, 0.7, 2.3, False), pl, (BLANC if n % 2 else CIEL) if s else "#8A6239")
                o.parent = ax
                b = a * math.tau / 4
                q = 1.5 + 2.2 * n
                o.location = (q * math.sin(b) + s * 1.4 * math.cos(b), 0, q * math.cos(b) - s * 1.4 * math.sin(b))
                o.rotation_euler = (0, b, 0)
                E.append((o, None, mx, 25.0))
    BOUGE.append(("ailes", ax))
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
        maison(x, y, 16, 12, 1, BLANC, BLEU, 2)
    for i in range(18):
        x, y = X + rnd.uniform(-115, 115), rnd.uniform(12, 24)
        add(rond(1.0, 1.6, 14), rnd.choice((BLEU, CIEL, BLANC)), x, y, 0.6)
        add(boule(1.6), rnd.choice((JAUNE, "#F6B6CC", BLANC, "#7FA8F0")), x, y, 3.0)
    bateau(X - 96, -56, 18, BLEU, CIEL, 1.0)
    bateau(X + 60, -66, 20, BLANC, BLEU, -1.0)
    NUITS and guirlande(X, (-112, -54, 54, 112), 18, 22)
    [lampadaire(X + a, 9.0) for a in (-90, -52, 52, 94)]


QU = dict(fleuve=fleuve, maison=maison_, jardin=jardin, ile=ile, nuit=ile, piano=jardin, voeux=jardin)


# ---------- stud panel
def mat_panneau(photo, X):
    e = bpy.data.objects.new("repere", None)
    sc.collection.objects.link(e)
    e.location = (X, YP, ZC)
    m = plastique(photo + "?" if False else None, rug=0.2 + 1e-6 * X, lueur=0)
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
    li(noeud(m, "BSDF_PRINCIPLED").outputs[0], x.inputs[2])
    li(x.outputs[0], noeud(m, "OUTPUT_MATERIAL").inputs[0])
    return m


def cadre(X, q=None):
    """the support changes with each district: sail of a junk, facade of a house, garden wall, screen on the beach"""
    q = {"nuit": "ile", "piano": "ecran", "voeux": "ecran"}.get(q or Q, q or Q)
    voile, facade, jard = q == "fleuve", q == "maison", q == "jardin"
    for k in range(18):  # back: brick bond, two blues (sail: light bands)
        for i in range(12 + k % 2):
            w = 4 if k % 2 and i in (0, 12) else 8
            add(
                brique(w, 1, 3.0, k == 17, seg=8),
                (BLANC if k % 3 else CIEL) if voile else (BLEU if (i * 7 + k * 5) % 9 else "#2B7BE4"),
                X - 48 + (w / 2 if i == 0 else 8 * i + (4 if not k % 2 else (0 if i < 12 else -2))),
                YP + 1.9,
                ZC - 27 + 3 * k,
            )
    for z in (ZC - 28, ZC + 27.02):
        [add(brique(8, 3, 1.0, z > ZC, seg=8), "#A8713F" if voile else ("#3F86E6" if facade else BLANC), X - 44 + 8 * i, YP + 0.9, z) for i in range(12)]
    if voile:  # the junk: blue hull, white trim, raised bow, mast and red pennant
        for k in range(8):
            c = BLANC if k == 6 else (JAUNE if k == 7 else (BLEU if k % 2 else "#0F55B8"))
            w = 72 + 5 * k
            d = 9 + 0.9 * k
            [add(brique(8, max(4, round(d)), 1.2, k == 7, seg=8), c, X + a, YP + 2, 0.7 + 1.2 * k) for a in np.arange(-w / 2 + 4, w / 2 - 3.9, 8)]
        for s_ in (-1, 1):
            [add(brique(5, 8 - k // 2, 1.2, seg=8), "#0F55B8" if k % 2 else BLEU, X + s_ * (54 + 1.5 * k), YP + 2, 6.7 + 1.2 * k) for k in range(7)]
        [add(rond(1.1, 2.4, 16), "#8A5A30" if k % 2 else "#A8713F", X, YP + 4.6, 9 + 2.4 * k) for k in range(31)]
        [
            add(brique(2, 0.6, 1.2, False), ROUGE if i % 2 else JAUNE, X + 2.2 + 2 * i, YP + 4.6, 78 + (j - 1.5) * 1.2 + 0.5 * math.sin(i * 0.8))
            for i in range(8)
            for j in range(max(1, 4 - i // 2))
        ]
        for x in (X - 48.6, X + 48.6):
            [add(brique(1.2, 1.6, 2.4, False), "#C79A62", x, YP + 0.9, ZC - 27 + 2.4 * k + 0.0) for k in range(22)]
    elif facade:  # the house: pillars with windows, red ground floor, tiered blue roof
        for s_ in (-1, 1):
            for k in range(28):
                add(brique(8, 6, 2.4, k == 27, seg=8), BLANC if k % 4 else CIEL, X + s_ * 53, YP + 1.6, 0.4 + 2.4 * k)
                k % 4 == 2 and add(brique(3, 0.5, 3.4, False), LUX, X + s_ * 53, YP - 1.6, 0.4 + 2.4 * k - 0.4, vit)
        for i in range(12):
            add(brique(8, 3, 5, False), ROUGE if i % 2 else "#B5121B", X - 44 + 8 * i, YP + 1.4, 0.4)
            add(brique(8, 3, 4.6, False), BLANC if i % 3 else CIEL, X - 44 + 8 * i, YP + 1.4, 5.4)
        for x in (X - 28, X, X + 28):
            add(brique(6, 1, 8, False), "#F2C14A", x, YP - 0.6, 0.4)
        for k in range(9):
            w = 116 - 11 * k
            [
                add(brique(min(8, w), 9 - k * 0.7, 1.8, True, seg=8), "#2C6FD6" if k % 2 else "#3F86E6", X + a, YP + 2.4, ZC + 28.2 + 1.8 * k)
                for a in np.arange(-w / 2 + 4, w / 2 - 3.9, 8)
            ]
    elif jard:  # the garden wall: white wall in bloom, greenery and sunflowers on top
        for k in range(8):
            [add(brique(8, 4, 1.2, seg=8), BLANC if (i + k) % 4 else PALE, X - 52 + 8 * i + 4 * (k % 2), YP + 1.4, 0.4 + 1.2 * k) for i in range(13)]
        for s_ in (-1, 1):
            [add(brique(4, 4, 1.2, k == 55, seg=8), BLANC if k % 6 else CIEL, X + s_ * 50.4, YP + 1.4, 0.4 + 1.2 * k) for k in range(8, 56)]
        for i in range(74):
            a = rnd.uniform(-52, 52)
            b_ = i % 5 == 0
            add(
                boule(1.6),
                JAUNE if b_ else rnd.choice(("#2FA060", "#3DB46A", "#2A8A55")),
                X + a,
                YP - 0.4 + rnd.uniform(-1, 2),
                ZC + 29.6 + rnd.uniform(0, 2.6),
            ).scale = (rnd.uniform(0.8, 1.5),) * 3
        for i in range(60):
            a = rnd.choice((-1, 1)) * rnd.uniform(48.6, 53)
            add(boule(1.6), rnd.choice(("#2FA060", "#3DB46A", BLANC, CIEL)), X + a, YP - 1.4, ZC + 30 - rnd.random() ** 1.6 * 46).scale = (
                rnd.uniform(0.5, 0.95),
            ) * 3
    else:
        for x in (X - 49, X + 49):
            [add(brique(2, 3, 1.2, k == 46, seg=8), BLANC, x, YP + 0.9, ZC - 28 + 1.2 * k) for k in range(47)]
        for x in (X - 34, X + 34):
            [add(brique(4, 3, 1.2, False), BLANC if k % 2 else CIEL, x, YP + 1.2, 0.4 + 1.2 * k) for k in range(8)]


PAN, BOU = [], []
X0 = 0.0


def panneau(X):
    m = mat_panneau(S["photo"], X)
    me = brique(1, 1, 1.0, seg=14, jeu=0.012)
    for j in range(ny):
        for i in range(nx):
            c = lin(S["couleurs"][ny - 1 - j][i])
            PAN.append((objet(me, m, "#FFFFFF", rot=(math.pi / 2, 0, 0)), X + (i + 0.5 - nx / 2), ZC + (j + 0.5 - ny / 2), c, i / nx, j / ny, rnd.random()))
    mw = plastique(S["photo"], rug=0.16, lueur=0.38 if Q == "nuit" else 0.42)
    bo = boule(4.4)
    for n, (u, v, r, c) in enumerate(S.get("boules") or []):
        dy = 2.4 + r * 96 * (0.75 + 0.5 * (n % 2))
        k = (D0 - dy) / D0
        s = r * 96 * k / 4.4 * (1.13 if Q == "jardin" else 1.0)
        o = objet(bo, mw, c)
        o.scale = (s,) * 3
        BOU.append(
            (
                o,
                X + (u - 0.5) * 96 * k,
                YP - 1 - dy,
                ZC + (0.5 - v) * 54 * k,
                lin(c),
                n / len(S["boules"]),
                (rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4), rnd.random() * 6),
                u,
            )
        )


# ---------- blue table, lighting
table = plaque(48, 48, seg=8)
xs = range(-9, 10) if Q != "tout" else range(-5, 26)
for i in xs:
    [objet(table, pl, BLEU, (48 * i, 48 * j, -0.0)) for j in range(-5 if Q != "tout" else -9, 7)]
if Q == "tout":
    for n, q in enumerate(ORDRE):
        QU[q](PASX * n)
        cadre(PASX * n, q)
        o = objet(brique(96, 0.6, 54, False), mat_panneau(S["panneaux"][q], PASX * n), BLANC, (PASX * n, YP - 0.3, ZC - 27))
        o.color[3] = 0
    for x, y, w, c, e, _ in S["titre"]:
        objet(brique(w, 1, 0.8), plastique(rug=0.25, lueur=0.46), c, (x * 4.6 + 1.5 * PASX, y * 4.6 - 147, e * 1.5 + 0.1)).scale = (4.6, 4.6, 1.6)
elif Q == "piano":  # giant screen + brick keyboard whose keys follow the real notes
    QU[Q](X0)
    cadre(X0)
    IMG = bpy.data.images
    ME = mat_panneau(S["video"] % 0, X0)
    NI = noeud(ME, "TEX_IMAGE")
    ecran = objet(plaque(96, 54, seg=10), ME, BLANC, (X0, YP - 0.6, ZC), rot=(math.pi / 2, 0, 0))
    ecran.color[3] = 0
    TOU = {}
    bl = [0, 2, 4, 5, 7, 9, 11]
    L0 = -42
    objet(brique(92, 16, 2.4, False), pl, ROUGE, (X0, 8, 3.0))
    objet(brique(92, 5, 2.4, seg=10), pl, ROUGE, (X0, 15.4, 5.4))
    [objet(brique(4, 16, 4.6, True, seg=8), pl, ROUGE, (X0 + s * 45, 8, 3.0)) for s in (-1, 1)]
    [objet(brique(2, 2, 1.2), pl, BLANC, (X0 + x, 15.4, 7.8)) for x in range(-30, 31, 10)]
    for x in (-36, 36):
        [objet(brique(3, 12, 0.8, False), pl, NUIT, (X0 + x, 8, 0.4 + 0.8 * k)) for k in range(3)]
    for n in range(36):
        o, d = divmod(n, 12)
        if d in bl:
            i = o * 7 + bl.index(d)
            TOU[n] = (objet(brique(4, 12, 1.6, False, jeu=0.10), pl, "#FBFBF6", (X0 + L0 + 4 * i + 2, 6.6, 5.4)), 5.4, lin("#FBFBF6"), lin("#3FA2F7"))
        else:
            i = o * 7 + sum(b_ < d for b_ in bl)
            TOU[n] = (objet(brique(2.2, 7, 1.6, False), pl, "#10131C", (X0 + L0 + 4 * i, 9.1, 6.9)), 6.9, lin("#10131C"), lin("#1467D8"))
elif (
    Q == "voeux"
):  # the speech on the giant screen; what is said gets built in front of it. objets: [(shape, x, y, z, rotation, size, start, duration, take-off or null)]
    from brick_objects import FORMES

    QU[Q](X0)
    E[:] = [q for q in E if not (q[1] is not None and abs(q[1] - X0) < 62 and q[2] < 33 and q[3] < 60 and q[2] > -14 and q[3] > 0.5)] if False else E
    cadre(X0)
    ME = mat_panneau(S["video"] % 0, X0)
    NI = noeud(ME, "TEX_IMAGE")
    ecran = objet(plaque(96, 54, seg=10), ME, BLANC, (X0, YP - 0.6, ZC), rot=(math.pi / 2, 0, 0))
    ecran.color[3] = 0
    TOU = {}
    OBJ = []
    for fo, x, y, z, rz, ta, t0, du, dec in S["objets"]:
        e = bpy.data.objects.new("objet", None)
        sc.collection.objects.link(e)
        e.location = (X0 + x, y, z)
        e.rotation_euler = (0, 0, rz)
        e.scale = (ta,) * 3
        V_ = voxels(FORMES[fo]())
        km = max(v[2] for v in V_) + 1
        R_ = random.Random(3)
        PI = []
        for a, b_, k, w, l, c, te in V_:
            o = objet(brique(w, l, 0.4, te, seg=8), pl, c)
            o.parent = e
            PI.append((o, a + w / 2, b_ + l / 2, k * 0.4, k / km, R_.random()))
        OBJ.append((e, PI, t0, du, dec, (X0 + x, y, z)))
elif S.get("enseigne"):  # city sign: large brick title on a blue wall, printed plate below (French text, date), mounted on two striped legs
    QU[Q](X0)
    EN = S["enseigne"]
    LET = []
    ys, L_, z0, z1 = 2.0, EN["larg"], 21.0, EN["haut"] + 21.0
    k_ = EN["pas"]
    ml = plastique(rug=0.25, lueur=EN["lueur"])
    cf, cb, ct = EN["fond"], EN["bord"], EN["lettre"]
    for s_ in (-1, 1):
        [
            LET.append((objet(brique(5, 4, 1.2, False), pl, BLANC if k % 2 else cb), X0 + s_ * L_ * 0.33, ys + 3, 0.4 + 1.2 * k, 0.08 * k / 17))
            for k in range(18)
        ]
    for j in range(int((z1 - z0) / 4)):
        for i in range(int(L_ / 8) + j % 2):
            w = 4 if j % 2 and i in (0, int(L_ / 8)) else 8
            x = -L_ / 2 + (w / 2 if i == 0 else 8 * i + (0 if j % 2 and i < int(L_ / 8) else (4 if not j % 2 else -2)))
            LET.append(
                (
                    objet(brique(w, 2, 4.0, False), pl, cf[0] if (i * 7 + j * 5) % 6 else cf[1]),
                    X0 + x,
                    ys + 1,
                    z0 + 4 * j,
                    0.10 + 0.22 * (0.6 * (i / 15) + 0.4 * j / 10),
                )
            )
    for i in range(int(L_ / 4)):
        [
            LET.append((objet(brique(4, 3, 1.4, z > z0, seg=8), pl, cb), X0 - L_ / 2 + 2 + 4 * i, ys + 0.5, z, 0.30 + 0.12 * i / (L_ / 4)))
            for z in (z0 - 1.4, z0 + 4 * int((z1 - z0) / 4))
        ]
    for x, y, w, _, _, u in EN["pieces"]:
        o = objet(brique(w, 1, 0.9, True, seg=8, jeu=0.03), ml, ct, rot=(math.pi / 2, 0, 0))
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
    LET.append((objet(me, imprime(EN["plaque"], EN["lueur_pl"]), BLANC), X0, ys - 0.25, z0 + 2.2 + b, 0.86))
else:
    QU[Q](X0)
    cadre(X0)
    panneau(X0)
if NUITS:
    monde(haut="#3E74D6", bas="#0C2A78", fond="#040F38", force=0.34, horizon="#2450B8")
    lampe((-120, -160, 200), (0, 0, 0), 0.2, 0.55, "#9FC0FF", "SUN")
elif SOIR:
    monde(haut="#7FA9EE", bas="#2A58B8", fond="#0F2F8A", force=0.6, horizon="#6C9BF0")
    lampe((-160, -120, 90), (0, 0, 0), 0.12, 2.4, "#FFD9B0", "SUN")
else:
    monde(haut="#E6F4FF", bas="#7DBBF0", fond="#64B2EE", force=0.80, horizon="#D6EEFF")
    lampe((-90, -130, 150), (0, 0, 0), 0.09, 3.0, "#FFF4E2", "SUN")
from convertible import auto, assembler, rouler, P as VOI

if NUITS or SOIR:  # headlights
    for y in (-5.9, 5.9):
        l = lampe((0, 0, 0), (0, 0, -1), 1, 60000, "#FFE9BF", "SPOT")
        l.data.spot_size = 1.0
        l.data.spot_blend = 0.8
        l.parent = auto
        l.location = (-1, y, 6)
        l.rotation_euler = Vector((-1, 0, -0.18)).to_track_quat("-Z", "Y").to_euler()


# ---------- motion
def trajet(K, t):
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
FIN = (Vector((X0, YP - 1 - D0, ZC)), Vector((X0, YP, ZC)), F0)
if Q in ("piano", "voeux"):
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]]
elif S.get("enseigne"):
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]]
elif Q != "tout":
    K = [(k[0], k[1], k[2], k[3]) for k in S["camera"]] + [(tt["plonge"], *FIN)]
else:
    X9 = 3 * PASX
    K = [
        (0, (X9, YP - 0.6 - D0, ZC), (X9, YP, ZC), F0),
        (S["attente"], (X9, YP - 0.6 - D0, ZC), (X9, YP, ZC), F0),
        (S["attente"] + 2.6, (X9 - 40, -190, 66), (X9 - 20, 0, 36), 42),
        (T - 1.6, (1.5 * PASX - 12, -560, 332), (1.5 * PASX, -28, 0), 27),
        (T, (1.5 * PASX, -580, 345), (1.5 * PASX, -30, 0), 27),
    ]
XS = X0 - 66 if Q != "tout" else 0
FAIT = set()
PD = [(o, x, y, z, max(0, math.hypot((x if x is not None else X0) - XS, (y + 24) * 1.1) / 190), rnd.random()) for o, x, y, z in E]


def retard(i, j, r):
    if Q == "fleuve":
        return j * 0.84 + 0.10 * abs(i - 0.5) + 0.06 * r  # the sail is hoisted
    if Q == "maison":
        return j * 0.55 + 0.20 * (0.5 + 0.5 * math.sin(i * 9)) * 0.9 + 0.25 * r  # downpour: the pieces pile up from the bottom to the top
    if Q == "jardin":
        return min(1, math.hypot((i - 0.5) * 1.5, j - 0.45) / 0.95) * 0.92 + 0.08 * r  # a wave starts from the center, each piece flips over
    if Q == "nuit":
        return min(
            1, (math.hypot((i - 0.5) * 1.5, j - 0.5) / 0.92) * 0.62 + ((math.atan2(j - 0.5, (i - 0.5) * 1.7) / math.tau) % 1) * 0.30 + 0.08 * r
        )  # spiral
    return i * 0.62 + j * 0.30 + 0.08 * r  # burst from left to right


def arrivee(x, z, i, j, r, u, k):
    u = min(1, max(0, u))
    P2 = math.pi / 2
    if Q == "fleuve":
        return (
            (x + 5 * k * math.sin(i * 14 + 5 * k), YP - 9 * math.sin(math.pi * u) * (0.4 + r), z - (z - 9) * k**1.2),
            (P2 + 1.6 * k, 2.2 * k * (r - 0.5), 0),
        ), 0
    if Q == "maison":
        e = min(1, u / 0.86)
        h = (1 - e * e) if u < 0.86 else 0.02 * math.sin((u - 0.86) / 0.14 * math.pi)
        return ((x + 7 * h * (r - 0.5), YP - 5 * h * r, z + (74 - z * 0.5) * h), (P2 + 5 * h * (r - 0.5), 4 * h * (r - 0.5), 0)), 0
    if Q == "jardin":
        return ((x, YP - 3.2 * math.sin(math.pi * u), z), (P2, math.pi * 0, math.pi * k)), min(1, k * 1.7)
    if Q == "nuit":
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


ETAT = {}


def naitre(o, x, y, z, u, h, vx, vy):
    """the brick bursts out of the table in an arc, overshoots, snaps in with a small bounce"""
    if u <= 0:
        cache(o, True)
        return
    cache(o, False)
    if u >= 1:
        o.location = (x, y, z)
        return
    a = min(1, u / 0.8)
    e = a * a * (3 - 2 * a)
    q = 1 - e
    o.location = (x + vx * q, y + vy * q, -1.5 + (z + 1.5) * e + h * 4 * a * (1 - a) * 0.9 + (0.16 * math.sin((u - 0.8) / 0.2 * math.pi) if u > 0.8 else 0))


def maj_piano(t):
    p, c, f = trajet(K, t)
    vise(p, c, f)
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    cam.data.dof.aperture_fstop = 0.12
    i = int(t * FPS + 0.5)
    for n, (o, x, y, z) in enumerate(E):
        if n not in FAIT and x is not None:
            o.location = (x, y, z)
            FAIT.add(n)
    im = bpy.data.images.load(S["video"] % min(i, S["nv"] - 1))
    old = NI.image
    NI.image = im
    old and bpy.data.images.remove(old)
    N_ = S["notes"][min(i, len(S["notes"]) - 1)] if Q == "piano" else None
    for n, (o, z, a, b_) in TOU.items():
        v = N_[n]
        o.location.z = z - 0.75 * v
        o.color = (*[a[k] + (b_[k] - a[k]) * v for k in range(3)], 1)
    if Q == "voeux":
        for e, PI, t0, du, dec, ici in OBJ:
            for o, x, y, z, k, r in PI:
                u = (t - t0 - (du - 0.5) * (0.86 * k + 0.14 * r)) / 0.5
                cache(o, u <= 0)
                if u > 0 and o.name not in FAIT:
                    if u >= 1:
                        FAIT.add(o.name)
                    q = max(0, 1 - u) ** 2
                    o.location = (x + (r - 0.5) * 26 * q, y - 14 * q * r, z + 16 * q * (0.4 + r) if u < 1 else z)
                    o.rotation_euler = (3 * q * (r - 0.5), 4 * q * (r - 0.5), 5 * q * (r - 0.5))
            if dec is not None:  # take-off: rolls, noses up, climbs and leaves on the right
                a = max(0, t - dec)
                e.location = (
                    ici[0] + 14 * a * a + 5 * a,
                    ici[1] - 3 * a * a,
                    ici[2] + 9 * max(0, a - 0.35) ** 2 + 0.5 * math.sin(t * 3) * lisse((t - t0 - du) / 0.4) * (a == 0),
                )
                e.rotation_euler[1] = -0.30 * lisse(a / 0.9)
    auto.rotation_euler = (0, 0, math.pi)
    auto.location = (XS - 10, -24, 0.42)
    bpy.context.view_layer.update()
    rouler(0)
    assembler(0, 0, 0)


def maj_enseigne(t):
    a, b = S["ecrit"]
    maj(t)
    for n, (o, x, y, z, u) in enumerate(LET):
        if ("L", n) in FAIT:
            continue
        q = (t - a - (b - a - 0.5) * u) / 0.5
        cache(o, q <= 0)
        k = pose(q)
        o.location = (x, y - 16 * k * (1 - 0.5 * k), z + 26 * k)
        if q >= 1:
            FAIT.add(("L", n))


def maj(t):
    p, c, f = trajet(K, t)
    vise(p, c, f)
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    n = lisse((t - tt.get("plonge", 1e9) + 1.6) / 1.2) if Q != "tout" else 0
    cam.data.dof.aperture_fstop = S.get("flou", 0.035) * (1 + 60 * n)
    if Q != "tout":
        a = min(1, max(0, t / tt["roule"]))
        s = 1 - (1 - a) ** 2.3
        auto.rotation_euler = (0, 0, math.pi)
        auto.location = (X0 + S.get("arret", -49) - 118 * (1 - s), -24, 0.42)
        bpy.context.view_layer.update()
        rouler(t)
        assembler(t, 0, 0)
        b0, b1 = tt["batir"]
        for n, (o, x, y, z, d, r) in enumerate(PD):
            if n in FAIT:
                continue
            route_ = z < 0.5 and -36 < (y if x is not None else 0) < -12
            u = (t - (b0 + (b1 - b0 - 0.7) * min(1, d * 0.86 + (z or 0) * 0.0022 + 0.05 * r))) / 0.7
            if route_ and x is not None:
                u = (t + 0.9 - max(0, (x - (XS - 100)) / 150) * tt["roule"] * 0.8) / 0.55
            if x is None:
                cache(o, u <= 0)
                o.scale = (max(0.01, min(1, u)),) * 3
            else:
                naitre(o, x, y, z, u, 7 + 7 * r, (r - 0.5) * 14, -6 * r)
            if u >= 1:
                FAIT.add(n)
        p0, p1 = tt["panneau"]
        n0, n1 = tt["net"]
        fl = lisse((t - tt["plonge"] + 0.3) / 0.3)
        for o, x, z, c, i, j, r in PAN:
            u = (t - p0 - (p1 - p0 - 0.75) * retard(i, j, r)) / 0.75
            k = 1 - lisse(u) if u < 1 else 0
            cache(o, u <= 0)
            et = ETAT.get(o.name, -1)
            if u <= 0:
                continue
            q = lisse((t - n0 - (n1 - n0 - 0.5) * (i * 0.7 + (1 - j) * 0.3)) / 0.5)
            if et == (q, k):
                continue
            ETAT[o.name] = (q, k)
            (o.location, o.rotation_euler), f_ = arrivee(x, z, i, j, r, u, max(0, k))
            o.color = (*(c if f_ <= 0 else [a_ + (b_ - a_) * f_ for a_, b_ in zip(c, lin(BLEU))]), 1 - q)
        for o, x, y, z, c, q, e, u_ in BOU:
            g0, g1 = tt["boules"]
            u = (t - g0 - (g1 - g0 - 0.65) * q) / 0.65
            k = pose(u)
            cache(o, u <= 0)
            o.location = (x, y - 26 * k, z + 10 * k)
            o.rotation_euler = (e[0] + 2 * max(0, k), e[1], e[2])
            o.color = (*c, 1 - lisse((t - tt["plonge"] + 0.25 - 0.35 * u_) / 0.75))
    else:
        s = lisse((t - S["attente"] - 1) / (T - S["attente"] - 1)) * 0.9 + 0.05
        auto.rotation_euler = (0, 0, math.pi)
        auto.location = (PASX * (1.0 + 1.6 * s), -24, 0.42)
        bpy.context.view_layer.update()
        rouler(t)
        assembler(t, 0, 0)
    for b in BOUGE:
        if b[0] == "ailes":
            b[1].rotation_euler = (0, 0.5 * t, 0)
        else:
            _, g, x, y, v, ph = b
            if Q == "tout" or t > tt["batir"][1]:
                w = 0.35 * math.sin(t * 1.5 + ph)
                dx = v * 1.6 * (t - (0 if Q == "tout" else tt["batir"][1]))
                for o, a, d, z in g:
                    o.location = (x + dx + a, y + d, z + 0.18 * math.sin(t * 1.5 + ph) + a * 0.012 * w)


rendre(maj_enseigne if S.get("enseigne") else maj_piano if Q in ("piano", "voeux") else maj)
