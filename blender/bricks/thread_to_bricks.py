"""thread_to_bricks.py: THE THREAD DRAWS, THE BRICKS BUILD. The thread works of version 1 (same blue threads, same red thread,
same lacquered blue) stretch out in space, then the bricks fill them from bottom to top and the threads withdraw.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P thread_to_bricks.py -- scenario.json out/ i0 i1 W H samples [--refaire]

Scenario keys:
    "quoi"      which work: "theiere" (teapot) | "coccinelle" (Beetle) | "oleron" (the island)
    "duree"     duration
    "fils"      [[ax, ay, az, bx, by, bz, shade, start], ...]: the blue threads; "r_fil": their radius  [0.10]
    "rouge"     [[x, y, z], ...]: the red thread; "rouge_t": when it is drawn; "r_rouge": its radius  [0.30];
                "rouge_fin": when it withdraws
    "monte"     [start, end]: when the bricks rise
    "signe"     rows of "0" and "1": a small sign built in bricks; "signe_fil": true = no bricks for it
    "cam"       [(t, position, target, focal), ...]; "diaph": aperture  [1.2]
    "fin"       {"roue_av": [u, v], "roue_ar": [u, v]}: where the wheels are in the photo that follows
    "roule"     when the Beetle starts rolling
    "barge", "by"  [x0, x1] and y of the raft that carries the car
    "trajet"    [start, end]: runs sea_crossing.py, the crossing from Saigon to Oléron ("jour": [a, b], night turns to day)
"""

import sys, os

ICI = os.path.dirname(os.path.abspath(__file__))
BLA = ICI
sys.path[:0] = [ICI, BLA]
from figurines import *

W_ = S["quoi"]
T = S["duree"]
M0, M1 = S["monte"]
rnd = random.Random(4)
pl = plastique(rug=0.22)
monde(haut="#6FA3F2", bas="#0E2F80", fond="#0B2560", force=0.62, horizon="#1B49A8")
lampe((-60, -80, 80), (0, 0, 12), 34, 105000, "#FFF1DC")
lampe((90, 40, 60), (0, 0, 16), 30, 42000, "#8CBCFF")
lampe((40, -110, 20), (0, 0, 12), 60, 26000, "#CFE2FF")
table = plaque(48, 48, seg=10)
[objet(table, plastique(rug=0.18), "#1448B4", (48 * i, 48 * j, 0)) for i in range(-5, 6) for j in range(-3, 6)]
# ---------- scaling of the threads
if W_ == "coccinelle":
    DX = 17.5
    g = lambda x, y, z: (DX + 16.2 * x, 13.8 * y, 3.2 + (z + 0.40) * 13 if z < -0.15 else 6.45 + (z + 0.15) * 9.4)
elif W_ == "theiere":
    E_ = 22.0
    g = lambda x, y, z: (E_ * x, E_ * y, E_ * (z + 0.74) + 0.3)
else:
    E_ = 30.0
    g = lambda x, y, z: (E_ * x, E_ * y, E_ * (z + 0.74) + 0.4)
TONS = ("#2C63D0", "#4E9BEE", "#9CD0F8", "#F2F8FF", "#E8BC5C", "#1E4FB4")
L = {}
zz = [q for f in S["fils"] for q in (g(*f[:3])[2], g(*f[3:6])[2])]
zb, zh = min(zz), max(zz)
tt = [f[7] for f in S["fils"]]
t0, t1 = min(tt), max(tt)
for f in S["fils"]:
    a, b_ = g(*f[:3]), g(*f[3:6])
    k = (int(9.99 * (f[7] - t0) / (t1 - t0 + 1e-6)), int(7.99 * (max(a[2], b_[2]) - zb) / (zh - zb + 1e-6)), int(f[6]))
    L.setdefault(k, []).append((a, b_))
FI = []
for (i, z, c), li in L.items():
    cu = bpy.data.curves.new("fils", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = S.get("r_fil", 0.10)
    cu.bevel_resolution = 1
    for a, b_ in li:
        sp = cu.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co = (*a, 1)
        sp.points[1].co = (*b_, 1)
    cu.materials.append(plastique(rug=0.3, lueur=0.22))
    o = bpy.data.objects.new("fils", cu)
    o.color = (*lin(TONS[c]), 1)
    sc.collection.objects.link(o)
    FI.append((o, cu, t0 + (t1 - t0) * i / 10, (z + 1) / 8))
R = [g(*p) for p in S["rouge"]]
if W_ == "coccinelle":  # the thread starts from his hand, runs along the ground and rises to draw the car
    A_ = [(-12.6, -9.6, 5.9), (-12.2, -10.6, 3), (-10.5, -11.0, 0.6), (-6.0, -10.0, 0.45), (-4.4, -7.6, 0.9), R[0]]
    Q_ = []
    for i in range(len(A_) - 1):
        p0, p1, p2, p3 = (np.array(A_[max(0, min(len(A_) - 1, i + k))], float) for k in (-1, 0, 1, 2))
        Q_ += [
            tuple(0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (3 * p1 - p0 - 3 * p2 + p3) * u**3))
            for u in np.linspace(0, 1, 14, endpoint=False)
        ]
    R = Q_ + R
ROU_ = Fil(R, S.get("r_rouge", 0.30), lueur=0.35)
# ---------- brick parts: PI = [(object, place, order, flight start, rotation)]
PI = []


def pose_(o, q, d=None):
    PI.append((o, o.location.copy(), q, Vector(d or (rnd.uniform(-9, 9), rnd.uniform(-9, 5), rnd.uniform(14, 30))), o.rotation_euler.copy()))


if W_ == "theiere":
    P = [
        (0, 0.34),
        (0.12, 0.34),
        (0.18, 0.32),
        (0.36, 0.55),
        (0.64, 0.655),
        (0.88, 0.60),
        (1.06, 0.44),
        (1.13, 0.33),
        (1.17, 0.30),
        (1.27, 0.10),
        (1.29, 0.055),
        (1.34, 0.09),
        (1.41, 0.01),
    ]
    C = {}
    ray = lambda z: float(np.interp(z / E_, [p[0] for p in P], [p[1] for p in P])) * E_ if z / E_ < 1.41 else 0

    def gros(CL, RL, c):
        CL = [Vector(g(x, 0, z)) for x, z in CL]
        n = 60
        for i in range(n + 1):
            u = i / n * (len(CL) - 1)
            j = min(int(u), len(CL) - 2)
            w = u - j
            p0, p1, p2, p3 = CL[max(j - 1, 0)], CL[j], CL[j + 1], CL[min(j + 2, len(CL) - 1)]
            p = 0.5 * ((2 * p1) + (p2 - p0) * w + (2 * p0 - 5 * p1 + 4 * p2 - p3) * w * w + (3 * p1 - p0 - 3 * p2 + p3) * w**3)
            r = float(np.interp(i / n, np.linspace(0, 1, len(RL)), RL)) * E_
            for x in range(int(p.x - r - 1), int(p.x + r + 2)):
                for y in range(int(-r - 1), int(r + 2)):
                    for k in range(int((p.z - r) / 0.4) - 1, int((p.z + r) / 0.4) + 2):
                        if (x + 0.5 - p.x) ** 2 + (y + 0.5) ** 2 + ((k + 0.5) * 0.4 - p.z) ** 2 < r * r and k >= 0:
                            C[(x, y, k)] = c

    gros([(0.50, -0.22), (0.74, -0.10), (0.88, 0.14), (1.06, 0.36)], (0.19, 0.13, 0.09, 0.075), "#2C86E8")
    gros([(-0.50, 0.22), (-0.82, 0.30), (-1.02, 0.08), (-0.94, -0.20), (-0.60, -0.30)], (0.062, 0.066, 0.066, 0.062, 0.058), "#5DB4F2")
    for k in range(0, 78):
        z = (k + 0.5) * 0.4
        r = ray(z)
        c = JAUNE if z < 2.6 or z > 28 else ("#F5F8FB" if z > 25 or 22 < z < 23.3 else (BLEU if (k // 3) % 7 else "#2C86E8"))
        if z > 1.41 * E_:
            break
        for x in range(-16, 16):
            for y in range(-16, 16):
                if math.hypot(x + 0.5, y + 0.5) < r:
                    C[(x, y, k)] = c
    for cx in (-0.62, 0.66):  # the two cups
        for k in range(0, 18):
            z = k * 0.4
            r = (0.09 + 0.09 * min(1, z / 7)) * E_
            for x in range(-6, 6):
                for y in range(-6, 6):
                    d = math.hypot(x + 0.5, y + 0.5)
                    if d < r and (d > r - 1.4 or k < 13):
                        C[(x + round(cx * E_), y - 16, k)] = "#B5702A" if d <= r - 1.4 and k == 12 else ("#F5F8FB" if k < 14 else "#5DB4F2")
    V = voxels(C)
    km = max(v[2] for v in V)
    for x, y, k, w, l, c, te in V:
        pose_(objet(brique(w, l, 0.4, te, seg=8), pl, c, (x, y, k * 0.4)), 0.90 * k / km + 0.06 * rnd.random())
    H = S["signe"]
    n = len(H)
    pas = 0.56 * E_ / n
    me = brique(0.52, 0.5, 0.52, False)
    for j in range(n):
        for i in () if S.get("signe_fil") else range(len(H[0])):
            if H[j][i] == "1":
                x, z = (i + 0.5 - len(H[0]) / 2) * pas, g(0, 0, -0.08)[2] + (n / 2 - j - 0.5) * pas
                y = -math.sqrt(max(1, ray(z) ** 2 - x * x)) - 0.35
                pose_(objet(me, plastique(rug=0.25, lueur=0.1), ROUGE, (x, y, z), rot=(0, 0, math.atan2(x, -y))), 0.90 + 0.10 * i / n, (0, -26, 4))
    G = [(1.06 * E_ + 1.2 * math.sin(u * 7) * u * 1.6 + 2.2 * u, 1.4 * math.cos(u * 6) * u, g(0, 0, 0.40)[2] + 17 * u) for u in np.linspace(0, 1, 140)]
    VAP = Fil(G, 0.26, lueur=0.35)
    if S.get("signe_fil"):
        ROU_.o.location.y = -0.75
elif W_ == "coccinelle":
    from convertible import auto, assembler, rouler, P as VOI, RA, RB, ZR

    elle, lui, volant = installe(auto, VOI, "aodai_rouge", "aodai_bleu", False)
    (ua, va), (ur, vr) = S["fin"]["roue_av"], S["fin"]["roue_ar"]
    f = 60.0
    larg = (RB - RA) / (ur - ua)
    Df = larg * f / 36
    cx = RA + (0.5 - ua) * larg
    cz = ZR + ((va + vr) / 2 - 0.5) * larg * 9 / 16
    CONF = [
        (
            objet(brique(1, 1, 0.4, True, seg=8), pl, rnd.choice((BLEU, CIEL, BLANC, JAUNE, ROUGE))),
            rnd.uniform(-14, 50),
            rnd.uniform(10, 30),
            0,
            rnd.random(),
            (rnd.random() * 6, rnd.random() * 6, rnd.random() * 6),
        )
        for _ in range(190)
    ]
    FIN = (Vector((cx, -7.4 - Df, cz + 2.2)), Vector((cx, -7.4, cz)), f)
else:
    from convertible import auto, assembler, rouler, P as VOI

    elle, lui, volant = installe(auto, VOI, "robe", "ete")
    eau = plastique(rug=0.07, clair=0.12)
    for i in range(-30, 30) if not S.get("trajet") else ():
        for j in range(-9, 16):
            pose_(
                objet(
                    brique(6, 6, 0.8, False, jeu=0.04),
                    eau,
                    rnd.choice(("#1E7BE0", "#2F8DEB", "#1A6FD2", "#53AEF2")),
                    (6 * i + 3, 6 * j + 3, 0.15 * rnd.random()),
                ),
                0.16 * (0.5 + i / 60) + 0.02 * rnd.random(),
                (0, 0, -9),
            )
    for _ in range(150):
        pose_(
            objet(brique(rnd.choice((1, 2, 3)), 1, 0.4), pl, BLANC, (rnd.randint(-90, 90), rnd.randint(-50, 80), 0.85)), 0.16 * rnd.random() + 0.04, (0, 0, -9)
        )

    def rond(r, h, r2=None):
        q = r2 or r
        return lathe([(r - 0.06, 0), (r, 0.06), (q, h - 0.08), (q - 0.06, h - 0.02)], 44)

    for px, r0 in ((0.62, 11.5), (-0.68, 13)):  # islets of sand and grass
        for k, c in enumerate(("#F1E2BE", "#F1E2BE", "#A9CF9A")):
            for x in range(-3, 4):
                for y in range(-3, 4):
                    if math.hypot(x, y) < 3.5 - 0.5 * k:
                        pose_(objet(brique(4, 4, 0.8), pl, c, (px * E_ + 4 * x, 4 * y, 0.9 + 0.8 * k)), 0.16 + 0.05 * k + 0.03 * rnd.random())
    X = 0.62 * E_
    for k in range(22):
        r = 8.1 - 3.0 * k / 21
        pose_(objet(rond(r, 1.6), pl, "#1A2233" if (k // 4) % 2 else BLANC, (X, 0, 2.2 + 1.6 * k)), 0.22 + 0.55 * k / 22, (0, 0, 36))
    z = 2.2 + 1.6 * 22
    lum = plastique(rug=0.3, lueur=2.6)
    pose_(objet(rond(7, 0.8), pl, BLANC, (X, 0, z)), 0.78, (0, 0, 30))
    [
        pose_(
            objet(brique(0.5, 0.5, 1.6, False), pl, "#1A2233", (X + 6.5 * math.cos(a * math.tau / 18), 6.5 * math.sin(a * math.tau / 18), z + 0.8)),
            0.80,
            (0, 0, 24),
        )
        for a in range(18)
    ]
    pose_(objet(rond(3.6, 5), lum, "#FFE9A8", (X, 0, z + 0.8)), 0.82, (0, 0, 24))
    pose_(objet(rond(4.6, 4.4, 0.5), pl, ROUGE, (X, 0, z + 5.8)), 0.86, (0, 0, 24))
    X2 = -0.68 * E_
    for k in range(14):
        r = 10.2 - 3.0 * k / 13
        pose_(objet(rond(r, 1.6), pl, BLANC, (X2, 0, 2.2 + 1.6 * k)), 0.26 + 0.5 * k / 22, (0, 0, 36))
    pose_(objet(rond(8.0, 8.5, 0.8), pl, BLEU, (X2, 0, 2.2 + 1.6 * 14)), 0.62, (0, 0, 30))
    [
        pose_(objet(brique(2.6, 0.5, 3.0, False), plastique(rug=0.1, lueur=0.9), "#FFE3A0", (X2 + a, -9.2 + 0.6 * (h > 5), h)), 0.55, (0, -14, 0))
        for a, h in ((-4, 6), (3.4, 6), (0, 14))
    ]
    ax = vide((X2, -0.34 * E_, g(0, 0, 0.12)[2]))
    AL = []
    o = objet(tube([(X2, -5, ax.location.z), (X2, -0.34 * E_ - 0.6, ax.location.z)], [1.0, 1.0], 14), pl, "#8A6239")
    pose_(o, 0.64, (0, -20, 0))
    for a in range(4):
        for n in range(9):
            for s_ in (0, 1):
                b_ = a * math.tau / 4
                q = 1.6 + 2.1 * n
                o = objet(brique(3.6, 0.6, 2.0, False) if s_ else brique(0.8, 0.8, 2.1, False), pl, (BLANC if n % 2 else CIEL) if s_ else "#8A6239")
                o.parent = ax
                o.location = (q * math.sin(b_) + s_ * 2.2 * math.cos(b_), 0, q * math.cos(b_) - s_ * 2.2 * math.sin(b_))
                o.rotation_euler = (0, b_, 0)
                pose_(o, 0.66 + 0.02 * n + 0.03 * a, (0, -24, 0))
    if S.get("trajet"):
        exec(open(ICI + "/sea_crossing.py").read(), globals())
    RAD = vide()
    [
        setattr(objet(brique(8, 6, 1.2, seg=8), pl, "#C79A62" if (i + j) % 2 else "#B98552", (-20 + 8 * i, -6 + 6 * j, 0.5)), "parent", RAD)
        for i in range(6)
        for j in range(3)
    ]
    [
        setattr(objet(rond(1.7, 44 if False else 3), pl, BLANC if a % 2 else ROUGE, (-24 + 6.8 * a, s_ * 10.4, 0.3)), "parent", RAD)
        for a in range(8)
        for s_ in (-1, 1)
    ]
    faisceau = [lampe((X, 0, z + 3), (X - 60, -40, z), 1, 0, "#FFE9A8", "SPOT")]
K = S["cam"]


def maj(t):
    m = (t - M0) / (M1 - M0)
    h0, h1 = S["rouge_t"]
    for o, cu, td, z in FI:
        u = min(1, max(0, (t - td) / 0.45))
        v = min(1, max(0, (m - z * 0.84) / 0.10))
        cache(o, u <= 0 or v >= 1)
        if 0 < u and v < 1:
            cu.bevel_factor_end = 1 - (1 - u) ** 3 if u < 1 else 1
            cu.bevel_factor_start = v
    ROU_.trace(lisse((t - S.get("rouge_fin", 1e9)) / 1.2), lisse((t - h0) / (h1 - h0)))
    for o, p, q, d, r in PI:
        u = (t - M0 - q * (M1 - M0 - 0.6)) / 0.6
        cache(o, u <= 0)
        k = pose(u) if 0 < u < 1 else 0
        o.location = p + d * k if u < 0.82 else p + Vector((0, 0, 0.5 * k))
        o.rotation_euler = (r.x + k * 0.8, r.y - k * 0.6, r.z + k * 0.9) if 0 < u < 0.82 else r
    if W_ == "theiere":
        VAP.trace(lisse((t - M1 - 0.9) / 2.2) * 0.5, lisse((t - M1) / 1.6))
        p, c, fo = chemin(K, t)
    elif W_ == "coccinelle":
        s = lisse((t - S["roule"]) / (T - 0.5 - S["roule"]))
        auto.location = (46 * (1 - s) if t > S["roule"] else 46, 0, 0)
        X0 = auto.location.x
        bpy.context.view_layer.update()
        assembler(t, M0, M1)
        rouler(t, M0, M1)
        for o, *_ in FI:
            o.location.x = X0
        ROU_.o.location.x = X0
        saute = [cles([(0, 0), (M1 - 0.15 + d, 0), (M1 + 0.75 + d, 1)], t)[0] for d in (0, 0.3)]
        o1 = 9.6 / 1.12
        for f, c, k, dep in ((elle, 1, saute[0], (-8.4, -13.5, 5.1)), (lui, -1, saute[1], (-12.2, -7.4, 5.1))):
            a = Vector(dep)
            b_ = Vector((22.4 if c > 0 else 18.0, 2.45 * c, 8.0))
            f.o.location = a.lerp(b_, k) + Vector((0, 0, 8.5 * math.sin(math.pi * k) + 0.25 * abs(math.sin(t * 3 + c)) * (k == 0) * (t > M0)))
            f.o.rotation_euler = (0, rad(-22) * math.sin(math.pi * k), rad(120 * (1 - k)) - math.tau * k * (0))
        dans = t > M1 + 1.1
        ex = "sourire" if t < M0 + 0.2 else ("oh" if t < M0 + 1.5 else "rire")
        elle.vie(t, ex)
        lui.vie(t, ex, 0.8)
        q = cles([(0, 0, 4), (M0, 0, 4), (M0 + 0.5, -8, -20), (M0 + 1.8, -8, -14), (M1 - 0.3, 10, 0), (M1 + 1.0, -46, 0)], t)
        elle.tete(*q)
        lui.tete(q[0] * 0.9, q[1])
        l = cles([(0, 20, 6), (M0 + 1.6, 20, 6), (M0 + 2.0, 150, 24), (M1 - 0.3, 120, 20), (M1 + 0.2, 165, 28), (M1 + 1.2, 30, 6)], t)
        elle.bras(1, *l)
        elle.bras(-1, *l)
        lui.bras(1, *cles([(0, 58, 0), (M1, 58, 0), (M1 + 0.4, 160, 20), (M1 + 1.3, 62, -4)], t))
        lui.bras(-1, *cles([(0, 52, 0), (M1, 52, 0), (M1 + 0.4, 160, 20), (M1 + 1.3, 62, -4), (M1 + 1.7, 62, -4), (M1 + 2.1, 160, 20)], t))
        for o, x, y, v, ph, r in CONF:
            q = t - S["roule"] - 0.25 - ph * 1.1
            cache(o, q < 0)
            z = 1 + 26 * q - 13 * q * q
            z = max(0.1, z)
            o.location = (x + 5 * (x - 17) / 30 * q, y, z)
            o.rotation_euler = (r[0] + 5 * q, r[1] + 4 * q, r[2]) if z > 0.1 else (0, 0, r[2])
        p, c, fo = chemin([(a, Vector(b_) + Vector((46, 0, 0)), Vector(c_) + Vector((46, 0, 0)), d_) for a, b_, c_, d_ in K] + [(T - 0.5, *FIN)], t)
    elif S.get("trajet"):
        p, c, fo = maj_traversee(t)
    else:
        a = S["barge"]
        x = a[0] + (a[1] - a[0]) * t / T
        RAD.location = (x, S["by"], 0.5 + 0.25 * math.sin(t * 1.7))
        RAD.rotation_euler = (0.012 * math.sin(t * 1.3), 0.012 * math.sin(t * 1.7), 0)
        auto.rotation_euler = (RAD.rotation_euler.x, RAD.rotation_euler.y, math.pi)
        auto.location = (x + 18, S["by"], RAD.location.z + 1.7)
        bpy.context.view_layer.update()
        assembler(t, 0, 0)
        rouler(0)
        ax.rotation_euler = (0, 0.5 - 0.5 * max(0, t - M1 * 0.8), 0)
        elle.vie(t, "rire" if t > 3.4 else "sourire")
        lui.vie(t, "sourire", 0.7)
        elle.tete(*cles([(0, 40, 0), (2.4, 40, 0), (3.2, -40, -14), (4.6, -36, -12), (5.4, 50, 0)], t))
        lui.tete(*cles([(0, 30, 0), (2.6, 30, 0), (3.4, -46, -14), (T, -40, -12)], t))
        elle.bras(-1, *cles([(0, 10, 6), (3.0, 10, 6), (3.6, 120, 12), (5, 110, 12)], t))
        faisceau[0].data.energy = 260000 * lisse((t - M1 + 0.4) / 0.6)
        faisceau[0].data.spot_size = 0.5
        faisceau[0].rotation_euler = Vector((math.cos(2.2 + 0.5 * t), -abs(math.sin(2.2 + 0.5 * t)), -0.35)).to_track_quat("-Z", "Y").to_euler()
        p, c, fo = chemin(K, t)
    vise(p, c, fo)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    cam.data.dof.aperture_fstop = S.get("diaph", 1.2)


rendre(maj)
