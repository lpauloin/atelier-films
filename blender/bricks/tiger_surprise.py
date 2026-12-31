"""tiger_surprise.py: THE FINAL SURPRISE. The Beetle drives past again; in the back, a small tornado of orange, black and
white bricks whirls and turns into a baby tiger in its seat; the parents turn round; the red thread writes the nickname
and the bricks fill it in.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P tiger_surprise.py -- scenario.json out/ i0 i1 W H samples [--refaire]

Scenario keys:
    "duree"     duration
    "pieces"    the bricks of the nickname; "contours": its outlines, drawn by the thread
    "tornade"   [start, full, end] of the tornado
    "sort"      when the tiger comes out; "rit": how long after that it laughs; "face": the angle its head ends at
    "retourne"  when the parents turn round
    "fil"       [a, b]: when the thread writes; "bati": [a, b]: when the bricks fill the nickname
    "arrive", "x0", "x1", "cap"  the car: arrival time, abscissa at the start and at the end, heading in degrees
    "ech", "haut", "xl"  scale, height and abscissa of the nickname  [1.0, 34, 0]
    "cam"       camera keys
"""

import sys, os

ICI = os.path.dirname(os.path.abspath(__file__))
BLA = ICI
sys.path[:0] = [ICI, BLA]
from figurines import *
from convertible import auto, assembler, rouler, P as VOI

rnd = random.Random(7)
pl = plastique(rug=0.22)
T = S["duree"]
monde(haut="#D8ECFB", bas="#3E8FE0", fond="#1450BE", force=0.55, horizon="#3F8CEC")
lampe((-90, -70, 80), (0, 0, 10), 30, 90000, "#FFF1DC")
lampe((70, -60, 60), (0, 0, 10), 40, 30000, "#BBD8FF")
table = plaque(48, 48, seg=8)
[objet(table, pl, "#1467D8", (48 * i, 48 * j, 0)) for i in range(-5, 6) for j in range(-3, 7)]
elle, lui, volant = installe(auto, VOI, "robe", "costume")
OR, NO, CR = "#FA8A1C", "#1B1614", "#FFF6E4"


class Tigre:
    def __init__(s, parent, p, ech):
        s.o = vide(p, parent)
        s.o.scale = (ech,) * 3
        s.e = ech
        s.parts = []
        s.ex = None

        def met(me, c, p=(0, 0, 0), par=None, rot=None):
            o = objet(me, pl, c, p, rot=rot)
            o.parent = par or s.o
            s.parts.append(o)
            return o

        for k in range(7):
            w = (2.5, 2.7, 2.7, 2.6, 2.4, 2.2, 1.9)[k]
            o = met(bloc(0.46, (w * 0.42, w * 0.5), (w * 0.42, w * 0.5), 0.06), NO if k in (2, 5) else OR, (0, 0, 0.46 * k))
            met(bloc(0.46, (0.10, w * 0.30), (0.10, w * 0.30), 0.04), CR, (-w * 0.42 - 0.03, 0, 0.46 * k))
        s.cou = vide((-0.1, 0, 3.1), s.o)
        s.V = {e: mat_image(f"{TEX}v_tigre_{e}.png") for e in ("sourire", "clin", "rire")}
        pr = (
            [(1.75, 0)]
            + [(2.48 - 0.73 * (1 - math.sin(a)), 0.62 - 0.62 * math.cos(a)) for a in [math.pi / 2 * i / 8 for i in range(1, 9)]]
            + [(2.48 - 0.80 * (1 - math.cos(a)), 2.75 + 0.85 * math.sin(a)) for a in [math.pi / 2 * i / 8 for i in range(0, 9)]]
        )
        s.t = met(lathe(pr, 72, 3.72), OR, par=s.cou)
        s.t.data = s.t.data.copy()
        s.t.data.materials.clear()
        s.t.data.materials.append(s.V["sourire"])
        [met(brique(1, 1, 0.34, True, seg=16), c, (x, y, 3.56), s.cou) for x, y, c in ((-0.5, -0.5, OR), (-0.5, 0.5, OR), (0.5, -0.5, NO), (0.5, 0.5, NO))]
        s.or_ = []
        for c in (-1, 1):
            e = vide((0.1, c * 1.72, 3.12), s.cou)
            e.rotation_euler = (rad(-c * 34), 0, 0)
            met(bille(0.86, 0.55, 1, 1), OR, (0, 0, 0.35), e)
            met(bille(0.54, 0.4, 1, 1), "#FFC9B8", (-0.32, 0, 0.33), e)
            s.or_.append(e)
        met(bille(0.62, 0.62, 1.25, 0.8), CR, (-2.30, 0, 1.02), s.cou).scale = (0.35, 1, 0.8)
        s.B = {}
        for c in (-1, 1):
            e = vide((-0.2, c * 1.12, 2.55), s.o)
            s.B[c] = e
            met(tube([(0, 0, 0), (-0.1, 0.35 * c, -0.5), (-0.45, 0.42 * c, -1.0), (-0.8, 0.36 * c, -1.25)], [0.42, 0.46, 0.44, 0.42]), OR, par=e)
            met(bille(0.50, 1, 1, 0.95), CR, (-0.98, 0.34 * c, -1.36), e)
            met(tube([(-0.05, 0.28 * c, -0.38), (-0.16, 0.37 * c, -0.60)], [0.49, 0.49]), NO, par=e)
            met(tube([(-0.6, 0.72 * c, 0.45), (-1.5, 0.86 * c, 0.5)], [0.52, 0.52]), OR)
            met(bille(0.58, 0.8, 1, 1.1), CR, (-1.9, 0.88 * c, 0.62))
            met(bille(0.22, 0.5, 1, 0.9), "#EE8C98", (-2.34, 0.88 * c, 0.60))
        s.q = vide((1.0, 0.3, 0.5), s.o)
        s.Q = []
        par = s.q
        for i in range(8):
            e = vide((0, 0, 0.46) if i else (0, 0, 0), par)
            met(brique(1, 1, 0.46, i == 7, seg=14), NO if i in (2, 4, 7) else OR, (0, 0, 0), e).scale = (0.72, 0.72, 1)
            s.Q.append(e)
            par = e
        for x, y, z, w, l, h, c in (
            (1.55, 0, -0.6, 0.7, 4.0, 5.4, "#5DB4F2"),
            (0.2, -2.05, -0.6, 2.6, 0.6, 2.1, "#5DB4F2"),
            (0.2, 2.05, -0.6, 2.6, 0.6, 2.1, "#5DB4F2"),
            (0.2, 0, -0.6, 2.8, 3.6, 0.6, BLANC),
        ):
            o = objet(bloc(h, (w / 2, l / 2), (w / 2, l / 2), 0.16), pl, c, (x, y, z))
            o.parent = s.o
            s.parts.append(o)
            SIEGE.append(o)

    def vie(s, t, ex):
        e = "clin" if ex == "sourire" and t % 2.3 < 0.13 else ex
        if e != s.ex:
            s.t.data.materials[0] = s.V[e]
            s.ex = e
        for i, q in enumerate(s.Q):
            q.rotation_euler = (0.16 * math.sin(t * 5 - i * 0.5) + 0.04, 0.10, 0)
        for c, o in zip((-1, 1), s.or_):
            o.rotation_euler = (rad(-c * 34 - 7 * c * max(0, math.sin(t * 6 + c)) ** 6), 0, 0)


SIEGE = []
PT = (27.4, 0, 12.6)
tig = Tigre(auto, PT, 1.12)
# the tornado: bricks in a spiral, narrow at the bottom, wide at the top
N = 360
TO = []
a0, a1, a2 = S["tornade"]
for i in range(N):
    c = (OR, OR, OR, NO, CR)[i % 5]
    w = rnd.choice((1, 1, 2))
    o = objet(brique(w, 1 if w == 1 else rnd.choice((1, 2)), 0.5, True, seg=8), pl, c)
    o.parent = auto
    TO.append((o, rnd.random(), rnd.random() * math.tau, rnd.uniform(0.8, 1.15), rnd.uniform(4, 9), rnd.random()))
# the nickname, standing behind the car
PC = S["pieces"]
E = S.get("ech", 1.0)
m0, m1 = S["bati"]
f0, f1 = S["fil"]
xs = [p[0] for p in PC]
YL, ZL = 26.0, S.get("haut", 34.0)
PI = []
SIG = vide((S.get("xl", 0), YL, ZL))
SIG.rotation_euler = (rad(82), 0, 0)
for x, y, w, c, e, _ in PC:
    o = objet(brique(w, 1, 1.2), pl, c, rot=None)
    o.parent = SIG
    o.scale = (E, E, 1.5)
    PI.append(
        (
            o,
            Vector((x * E, y * E, 1.8 * e)),
            0.8 * (x - min(xs)) / (max(xs) - min(xs)) * 0.6 + 0.35 * rnd.random(),
            Vector((rnd.uniform(-8, 8), rnd.uniform(6, 26), rnd.uniform(14, 34))),
        )
    )
CT = [Fil([(x * E, y * E, 0.75) for x, y in c], 0.30, lueur=0.5) for c in S["contours"]]
[setattr(f.o, "parent", SIG) for f in CT]
n = [len(c) for c in S["contours"]]
lg = np.r_[0, np.cumsum(n)] / sum(n)


def maj(t):
    s = min(1, t / S["arrive"])
    x = S["x0"] + (S["x1"] - S["x0"]) * (1 - (1 - s) ** 2)
    saut = 0.5 * math.exp(-4 * max(0, t - S["sort"])) * abs(math.sin(9 * (t - S["sort"]))) * (t > S["sort"])
    ca = rad(180 + S["cap"])
    auto.location = (S["x1"] + (x - S["x1"]) * math.cos(ca), -20 + (x - S["x1"]) * math.sin(ca), 0.05 + 0.05 * math.sin(t * 20) * (s < 1) + saut)
    auto.rotation_euler = (0, 0, rad(S["cap"]))
    bpy.context.view_layer.update()
    rouler(t)
    assembler(t, 0, 0)
    g = lisse((t - a0) / (a1 - a0))
    fin = (t - a1) / (a2 - a1)
    for o, h, ph, r, om, q in TO:
        ne = (t - a0) / (a1 - a0) * 1.25 - h * 0.7 - q * 0.25
        u = min(1, max(0, (fin - q * 0.45) / 0.55))
        cache(o, bool(ne <= 0 or u >= 1))
        if o.hide_render:
            continue
        hh = (h + t * 0.35) % 1
        R = (0.7 + 4.2 * hh**1.25) * r * min(1, ne * 2.5) * (1 - u) ** 0.8
        an = ph + om * t * 1.5 + 3 * hh
        z = 13 * hh * g * (1 - u) + 2.6 * u
        X = 1.1 * math.sin(t * 5 + hh * 4) * hh
        o.location = (PT[0] - 0.3 + R * math.cos(an) + X * (1 - u), R * math.sin(an), PT[2] - 0.2 + z)
        o.rotation_euler = (0.3 * math.sin(an * 2), 0.4 * math.sin(an + ph), an)
        k = min(1, ne * 3) * (1 - 0.55 * u)
        o.scale = (k,) * 3
    v = (t - S["sort"]) / 0.55
    [cache(o, bool(v <= 0)) for o in tig.parts]
    k = max(0.01, min(1, v) ** 0.6 + 0.22 * math.exp(-5 * max(0, v - 0.6)) * math.sin(8 * max(0, v - 0.6))) if v > 0 else 0.01
    tig.o.scale = (tig.e * (2 - k) if k > 0.5 else tig.e * k, tig.e * (2 - k) if k > 0.5 else tig.e * k, tig.e * k)
    b = t - S["sort"]
    tig.vie(t, "rire" if b > S["rit"] else "sourire")
    tig.cou.rotation_euler = (
        rad(7 * math.sin(b * 2.4)),
        rad(-3),
        -rad(cles([(0, 0), (0.5, 0), (1.0, 26), (1.6, 26), (2.1, 62), (2.8, 62), (3.4, S["face"]), (99, S["face"])], b)[0]),
    )
    for c in (-1, 1):
        h = cles([(0, 20), (0.35, 175), (1.0, 160), (1.5, 30), (S["rit"], 30), (S["rit"] + 0.4, 168), (99, 168)], b)[0]
        tig.B[c].rotation_euler = (rad(c * (14 + (14 * math.sin(t * 11 + c) if h > 120 else 0))), rad(h), 0)
    r = S["retourne"]
    ro = "oh" if r + 0.1 < t < r + 1.7 else ("rire" if t >= r + 1.7 else "sourire")
    elle.vie(t, ro)
    lui.vie(t, ro, 0.8)
    f = S["face"]
    elle.tete(*cles([(0, 20, 0), (r - 0.1, 20, 0), (r + 0.45, 112, -4), (r + 2.6, 108, -4), (r + 3.3, f, -2), (99, f, -2)], t))
    lui.tete(*cles([(0, 10, 0), (r + 0.1, 10, 0), (r + 0.65, 84, -6), (r + 2.8, 84, -6), (r + 3.5, f, -2), (99, f, -2)], t))
    lui.o.location.z = 8.0 + 1.5 * lisse((t - r - 0.2) / 0.4)
    br = cles([(0, 12), (r + 3.3, 12), (r + 3.9, 158), (99, 158)], t)[0]
    elle.bras(1, br, 14 + (14 * math.sin(t * 9) if br > 120 else 0))
    w = min(1, max(0, (t - f0) / (f1 - f0)))
    for q, a, b_ in zip(CT, lg, lg[1:]):
        q.trace(0, (w - a) / (b_ - a))
        cache(q.o, bool(w <= a))
    for o, p, q, d in PI:
        u = (t - m0 - min(1, q) * (m1 - m0 - 0.65)) / 0.65
        cache(o, bool(u <= 0))
        k = pose(u) if u < 1 else 0
        o.location = p + d * k
        o.rotation_euler = (1.4 * k, -1.1 * k, k) if 0 < u < 0.82 else (0, 0, 0)
    p, c, f = chemin(S["cam"], t)
    vise(p, c, f)
    cam.data.dof.use_dof = False


rendre(maj)
