"""brick_lantern_garland.py: THE NIGHT OF THE LANTERNS. The red thread becomes a garland above the sea of bricks; along the thread,
brick lanterns assemble and light up one after the other, each with a real photo inside (shown as it is).

Usage (the arguments are read by ../bricks/brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P brick_lantern_garland.py -- scenario.json out/ i0 i1 W H samples [--refaire]

Scenario keys:
    "duree"    duration
    "photos"   [{"img": photo file, "coul": "#rrggbb" colour of the lantern}, ...]
    "allume"   [t, ...]: when each lantern lights up
    "vfil", "fil0"  speed of the tip of the thread and its starting abscissa
    "cam"      [(t, abscissa along the thread, distance back, height, focal, sideways offset), ...]
    "cadre"    how much of the photo the round opening shows  [0.41]
    "gros", "bascule"  optional second set of camera keys, relative to the raft, and the [t0, t1] of the switch to it
"""

import sys, os

ICI = os.path.dirname(os.path.abspath(__file__))
BLA = ICI + "/../bricks"
sys.path[:0] = [ICI, BLA]
from figurines import *

T = S["duree"]
rnd = random.Random(9)
pl = plastique(rug=0.22)
PAS = 21.0
N = len(S["photos"])
HZ = 44.0
R = 8.6
monde(haut="#3E74D6", bas="#0C2A78", fond="#050F3A", force=0.50, horizon="#1E46A8")
lampe((-120, -160, 200), (0, 0, 0), 0.2, 0.5, "#9FC0FF", "SUN")
eau = plastique(rug=0.07, clair=0.10)


def fil_z(x):
    k = x / PAS + 0.5
    u = k - math.floor(k)
    return HZ + 3.5 * (2 * u - 1) ** 2 + math.sin(x * 0.021)


def fil_y(x):
    return 7 * math.sin(x * 0.017)


X0, X1 = -70.0, N * PAS + 60
for i in range(int(X0 / 6) - 12, int(X1 / 6) + 14):
    for j in range(-8, 26):
        objet(brique(6, 6, 0.8, False, jeu=0.04), eau, rnd.choice(("#1E5FC0", "#2468CC", "#1A52AE", "#2F7FE0")), (6 * i, 6 * j, 0.25 * rnd.random()))
for _ in range(260):
    objet(brique(rnd.choice((1, 2)), 1, 0.4), pl, "#DCEBFF", (rnd.randint(int(X0) - 60, int(X1) + 60), rnd.randint(-40, 140), 0.95))
tronc = lathe([(0.8, 0), (0.8, 1.55)], 10)
lueur_f = plastique(rug=0.2, lueur=2.5)
for i in range(-6, int(X1 / 22) + 6):  # in the distance: pines, low houses, lit windows
    x = 22 * i + rnd.uniform(-5, 5)
    y = 150 + rnd.uniform(0, 14)
    objet(brique(24, 18, 2.4, True, seg=6), pl, "#3E6E9E", (x, y, 0))
    h = rnd.choice((14, 18, 24))
    if i % 3:
        for k in range(int(h / 1.6)):
            objet(tronc, pl, "#4A3A34", (x, y, 2.4 + 1.6 * k))
        for a, b_, r_, c in ((0, 0, 1.3, "#1B5E54"), (-5, -2, 0.9, "#22705F"), (5, -1.4, 1.0, "#18564E")):
            objet(boule(5.6), pl, c, (x + a, y, 2.4 + h + b_)).scale = (r_, r_, r_ * 0.55)
    else:
        [objet(brique(14, 8, 2.4, False), pl, "#C9DDF6", (x, y - 4, 2.4 + 2.4 * k)) for k in range(4)]
        [objet(brique(16, 9 - 2 * k, 1.2, True, seg=6), pl, BLEU, (x, y - 4, 12 + 1.2 * k)) for k in range(4)]
        [objet(brique(2, 0.6, 3, False), lueur_f, "#FFD98C", (x + a, y - 8.2, 5)) for a in (-4, 0, 4)]


def photo_(f):
    m = bpy.data.materials.new("photo")
    m.use_nodes = True
    nt = m.node_tree
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f, check_existing=True)
    t.interpolation = "Cubic"
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], noeud(m, "OUTPUT_MATERIAL").inputs[0])
    return m, e.inputs[1]


# the lantern: a ball of plates open at the front, a ring of bricks, white caps
RF = 6.7
C = {}
for x in range(-10, 10):
    for y in range(-10, 10):
        for k in range(-26, 26):
            z = (k + 0.5) * 0.4
            d = math.sqrt((x + 0.5) ** 2 + (y + 0.5) ** 2 + (z * 1.08) ** 2)
            if R - 1.9 < d < R and not (y + 0.5 < -2.5 and math.hypot(x + 0.5, z) < RF):
                C[(x, y, k)] = "t" if (k // 2) % 5 else "b"
for x in range(-4, 4):
    for y in range(-4, 4):
        for k in list(range(18, 23)) + list(range(-23, -18)):
            if math.hypot(x + 0.5, y + 0.5) < 3.4 - 0.22 * abs(abs(k) - 18):
                C[(x, y, k)] = "w"
bague = plastique(rug=0.25, lueur=0.34)
V = voxels(C)
LA = []


def rondelle(r, n=72):
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new()
    v = [bm.verts.new((r * math.cos(a), 0, r * math.sin(a))) for a in [math.tau * i / n for i in range(n)]]
    f = bm.faces.new(v)
    q = S.get("cadre", 0.41)
    for l in f.loops:
        l[uv].uv = (0.5 + l.vert.co.x / r * q, 0.5 + l.vert.co.z / r * q)
    me = bpy.data.meshes.new("photo")
    bm.to_mesh(me)
    bm.free()
    return me


for n, d in enumerate(S["photos"]):
    x = n * PAS
    y, z = fil_y(x), fil_z(x)
    e = vide((x, y, z))
    c = d["coul"]
    cl = "#FFFFFF" if c != "#F4E9D2" else "#5DB4F2"
    m = plastique(rug=0.2, lueur=0.001 + n * 1e-6)
    b_ = noeud(m, "BSDF_PRINCIPLED")
    b_.inputs["Transmission Weight"].default_value = 0.15
    P = []
    for a, b2, k, w, l, q, te in V:
        o = objet(brique(w, l, 0.4, te, seg=6), m if q != "w" else pl, {"t": c, "b": cl, "w": BLANC}[q])
        o.parent = e
        P.append(
            (
                o,
                Vector((a, b2, k * 0.4 - 11.8)),
                0.75 * (k + 26) / 52 + 0.12 * rnd.random(),
                Vector((rnd.uniform(-12, 12), rnd.uniform(-18, 6), rnd.uniform(-16, -4))),
            )
        )
    for i in range(30):
        a = math.tau * i / 30
        o = objet(brique(1.36, 0.9, 1.1, True, seg=6), bague, BLANC if i % 2 else JAUNE, rot=(0, -a + math.pi / 2, 0))
        o.parent = e
        P.append((o, Vector(((RF + 0.1) * math.cos(a), -5.9, (RF + 0.1) * math.sin(a) - 11.8)), 0.80 + 0.15 * i / 30, Vector((0, -14, 0))))
    ph, inten = photo_(d["img"])
    o = bpy.data.objects.new("photo", rondelle(RF - 0.1))
    o.data.materials.append(ph)
    sc.collection.objects.link(o)
    o.parent = e
    o.location = (0, -5.2, -11.8)
    for k in range(4):
        q = objet(brique(1, 1, 1.2, False), pl, ROUGE if k % 2 else "#E0303A", (0, 0, -22.2 - 1.15 * k))
        q.scale = (1 - 0.12 * k, 1 - 0.12 * k, 1)
        q.parent = e
        P.append((q, q.location.copy(), 0.9, Vector((0, 0, -10))))
    at = Fil([(0, 0, 0), (0, 0, -1.4), (0, 0, -2.6)], 0.24, lueur=0.4)
    at.o.parent = e
    l = lampe((x, y - 11, z - 21), (x, y, 0), 6, 0, c, "POINT")
    l.data.shadow_soft_size = 3
    hal = lampe((x, y - 1, z - 12), (x, y, z - 20), 1, 0, "#FFE7C0", "POINT")
    hal.data.shadow_soft_size = 2
    LA.append(dict(e=e, P=P, m=b_.inputs["Emission Strength"], ph=inten, o=o, l=l, hal=hal, n=n, fait=False, at=at.o))
G_ = Fil([(X0 + (X1 - X0) * i / 900, fil_y(X0 + (X1 - X0) * i / 900), fil_z(X0 + (X1 - X0) * i / 900)) for i in range(901)], 0.30, lueur=0.5)
amp = []
am = lathe([(0.05, -0.8), (0.55, -0.5), (0.62, 0), (0.4, 0.4), (0.05, 0.5)], 14)
mam = plastique(rug=0.3, lueur=6.0)
for i in range(int((X1 - X0) / 7)):
    x = X0 + 7 * i + 3.5
    if not (abs((x / PAS) - round(x / PAS)) < 0.1 and -1 < x / PAS < N - 0.5):
        amp.append((objet(am, mam, "#FFDF9E", (x, fil_y(x), fil_z(x) - 0.9)), x))
for y, z, dx in ((60, 62, 9), (96, 70, 4)):  # garlands in the background, small glowing balls
    Fil([(X0 - 60 + (X1 - X0 + 120) * i / 500, y, z + 3 * math.sin(i * 0.19)) for i in range(501)], 0.22, lueur=0.3)
    for i in range(int((X1 - X0 + 120) / 15)):
        q = i % 3
        objet(
            boule(4.4), plastique(rug=0.2, lueur=(0.9, 0.7, 1.1)[q]), ("#2F7FE8", "#F6E6C6", "#37B6D8")[q], (X0 - 60 + 15 * i + dx, y, z - 6 - 2 * (i % 2))
        ).scale = (0.72,) * 3
from convertible import auto, assembler, rouler, P as VOI

elle, lui, volant = installe(auto, VOI, "robe", "ete")
assembler(0, 0, 0)
rouler(0)
RAD = vide((0, 0, 0))
[
    setattr(objet(brique(8, 6, 1.2, True, seg=8), pl, "#C79A62" if (i + j) % 2 else "#B98552", (-20 + 8 * i, -6 + 6 * j, 0.5)), "parent", RAD)
    for i in range(6)
    for j in range(3)
]
for a in range(8):
    [setattr(objet(boule(1.6), plastique(rug=0.3, lueur=3.0), "#FFE0A0", (-24 + 6.8 * a, s_ * 9.4, 2.6)), "parent", RAD) for s_ in (-1, 1)]
av = lampe((0, 0, 0), (0, 0, -1), 16, 7000, "#FFE7C8")
av.parent = RAD
av.location = (6, -34, 26)
av.rotation_euler = (Vector((0, 0, 10)) - Vector((6, -34, 26))).to_track_quat("-Z", "Y").to_euler()
K = [np.array([k[1], *k[2:6]], float) for k in S["cam"]]
TK = [k[0] for k in S["cam"]]
allume = S["allume"]


def camera(t):
    n = next((i for i in range(len(TK) - 1) if t <= TK[i + 1]), len(TK) - 2)
    h = TK[n + 1] - TK[n]
    s = min(1, (t - TK[n]) / h)
    m = lambda i: 0 * K[0] if i in (0, len(K) - 1) else (K[i + 1] - K[i - 1]) / (TK[i + 1] - TK[i - 1])
    return (2 * s**3 - 3 * s * s + 1) * K[n] + (s**3 - 2 * s * s + s) * h * m(n) + (-2 * s**3 + 3 * s * s) * K[n + 1] + (s**3 - s * s) * h * m(n + 1)


def xr(t):
    return camera(t)[0] - 14 + 9 * math.sin(t * 0.22)


def maj(t):
    xc, rec, hau, fo, dx = camera(t)
    x = xr(t)
    RP = Vector((x, -2, 0))
    p, c = (xc + dx, fil_y(xc) - rec, HZ - 11.5 + hau), (xc, fil_y(xc), HZ - 11.5 + hau * 0.15)
    if S.get("gros"):
        G9 = [(a, RP + Vector(b_), RP + Vector(c_), f_) for a, b_, c_, f_ in S["gros"]]
        k = lisse((t - S["bascule"][0]) / (S["bascule"][1] - S["bascule"][0]))
        p2, c2, f2 = chemin(G9, t)
        k0 = 1 - lisse((t - 0.9) / 2.2)
        if k0 > 0:
            k = k0
        p, c, fo = Vector(p).lerp(p2, k), Vector(c).lerp(c2, k), fo + (f2 - fo) * k
    vise(p, c, fo)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length - 5
    cam.data.dof.aperture_fstop = 0.9
    xf = t * S["vfil"] + S["fil0"]
    G_.trace(0, (xf - X0) / (X1 - X0))
    for o, x in amp:
        cache(o, xf < x)
    for L in LA:
        t0 = allume[L["n"]]
        u = (t - t0) / 1.5
        if not L["fait"]:
            for o, p_, q, d in L["P"]:
                w = (u - q * 0.72) / 0.28
                cache(o, w <= 0)
                k = pose(w) if 0 < w < 1 else 0
                o.location = p_ + d * max(0, k)
            L["fait"] = u > 1.2
            cache(L["at"], u <= 0)
            cache(L["o"], u < 0.9)
        g = lisse((t - t0 - 1.45) / 0.45)
        vac = 1 + 0.03 * math.sin(t * 3 + L["n"])
        L["m"].default_value = 0.03 + 0.62 * g * vac
        L["ph"].default_value = min(1.0, 0.12 + 0.88 * g)
        L["l"].data.energy = 2600 * g
        L["hal"].data.energy = 1500 * g
        L["e"].rotation_euler = (rad(1.2) * math.sin(t * 0.9 + L["n"]), rad(2.6) * math.sin(t * 1.1 + 1.7 * L["n"]), rad(5) * math.sin(t * 0.6 + L["n"]))
    x = xr(t)
    RAD.location = (x, -2, 0.6 + 0.3 * math.sin(t * 1.4))
    RAD.rotation_euler = (0.012 * math.sin(t * 1.2), 0.015 * math.sin(t * 1.6), 0)
    auto.location = (x + 18, -2, RAD.location.z + 1.4)
    auto.rotation_euler = (RAD.rotation_euler.x, RAD.rotation_euler.y, math.pi)
    elle.vie(t, "sourire")
    lui.vie(t, "sourire", 0.9)
    q = S["bascule"][1]
    elle.tete(*cles([(0, 52, -8), (1.0, 40, -8), (1.8, 20, -26), (q + 0.6, 30, -18), (q + 1.6, 40, 0)], t))
    lui.tete(*cles([(0, 26, -10), (1.2, 26, -10), (2.0, 20, -28), (q + 1.0, 30, -24), (q + 2.0, 34, 0)], t))
    t > q + 1.4 and (elle.visage("rire"), elle.bras(1, 158, 18 + 15 * math.sin(t * 8.5)))
    t > q + 2.0 and lui.visage("rire")
    av.data.energy = 9000


rendre(maj)
