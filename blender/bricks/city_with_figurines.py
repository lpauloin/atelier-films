"""city_with_figurines.py: the city of city.py, with the two figurines in the convertible and the red thread that
traces the road and draws each outline before the bricks.

This script reads the text of city.py, replaces a few exact pieces of it, and executes the result:
those pieces of city.py must stay written exactly as the replacements below expect them.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P city_with_figurines.py -- scenario.json out/ i0 i1 W H samples [--redo]
With --module on the command line the scene is built but not rendered.

Scenario keys: those of city.py, plus:
    "tenues"   [her outfit, his outfit]  ["robe", "suit"]
    "gag"      "chapeau" (hat) | "cadeaux" (gifts) | "mouette" (seagull) | "boxes" (tins) | "chanson" (song) |
               "epaule" (shoulder); "mine": their expression when there is no gag  ["sourire"]; "beats": beat of the song
    "route"    [(t, x), ...]: the abscissa of the car over time
    "cam2"     [(t, position, target, focal, share that follows the car), ...]; "aperture": aperture  [0.5]
    "signboard", "thread"  the sign whose frame the thread draws, and the [a, b] of that drawing
    "names"     the final, [n0, n1, m0, m1]: a tightened city, a sea of bricks, the first names standing above the roofs;
               with "contours", "titre", "ech_noms", "x_names", "z_names", "jetee", "lights", "scene", "pasx"
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]


def swap(text, old, new):
    """replace one exact piece of the city script; stop if it is not found exactly once (the city script changed)"""
    if text.count(old) != 1:
        raise SystemExit(f"city_with_figurines.py: this piece of city.py was expected exactly once, found {text.count(old)} times:\n{old}")
    return text.replace(old, new)


src = open(BLA + "/city.py").read()
src = swap(src, "os.path.dirname(os.path.abspath(__file__))", "BLA")
src = swap(src, "PASX = 250.0\n", "PASX = S.get('pasx', 250.0)\n")
src = swap(
    src,
    "        QU[q](PASX * n)\n        cadre(PASX * n, q)\n",
    "        nE = len(E)\n        QU[q](PASX * n)\n        serre(n, nE)\n        cadre(PASX * n, q)\n",
)
src = swap(
    src[: src.rindex("rendre(maj_enseigne")],
    "objet(brique(w, 1, 0.8), plastique(rug=0.25, lueur=0.46), c, (x * 4.6 + 1.5 * PASX, y * 4.6 - 147, e * 1.5 + 0.1)).scale = (4.6, 4.6, 1.6)",
    "LT.append(objet(brique(w, 1, 0.8), plastique(rug=0.25, lueur=0.46), c, (x * 4.6 + 1.5 * PASX, y * 4.6 - 147, e * 1.5 + 0.1)))\n        LT[-1].scale = (4.6, 4.6, 1.6)",
)
LT = []


def tighten(n, nE):
    """tightened city of the final: each district keeps only what fits between its neighbours (the towers at the back stay); the sea is rebuilt in one piece"""
    if not S.get("step_x"):
        return
    for q in E[nE:]:
        o, x, y, z = q
        if x is not None and ((abs(x - STEP_X * n) > STEP_X / 2 - 1 and y < 100) or y < -36.5):
            o.hide_render = True


exec(compile(src, "ville", "exec"), globals())
from figurines import *


def _in_car(x, y, X=0):
    return auto.matrix_world @ Vector((x, y, X))


her, him, steering_wheel = install(auto, CAR, *S.get("outfits", ["dress", "suit"]))
RT = S.get("route")
G = S.get("gag")
C2 = S.get("cam2")
XA = -170.0
XB = 200.0
fr = [(XA + (XB - XA) * i / 500, -24 + 1.1 * math.sin(i * 0.16) + 0.5 * math.sin(i * 0.41), 0.72) for i in range(501)]
road_thread = Thread(fr, 0.42) if Q != "all" else None
FC = None
if S.get("signboard"):  # the thread draws the frame of the sign, the bricks fill it
    a, z0_, z1_ = S["signboard"]["width"] / 2 + 1.6, 19.2, 21 + S["signboard"]["height"] + 1.8
    corners = [(-a * 0.66, 0.6), (-a * 0.66, z0_), (-a, z0_), (-a, z1_), (a, z1_), (a, z0_), (-a * 0.66, z0_)]
    P_ = []
    for p, q in zip(corners, corners[1:]):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 1.5))
        P_ += [(p[0] + (q[0] - p[0]) * i / n, 0.0, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]
    FC = Thread([(x, y, z) for x, y, z in P_], 0.55, glow=0.3)
# ---------- props
pl2 = plastic(roughness=0.24001)
ACC = []
if G == "hat":  # conical hat: it flies off his head, she catches it
    chapter = empty()
    chapter.scale = (1.32,) * 3
    co = make_object(lathe([(2.95, 0), (2.9, 0.12), (0.12, 1.75), (0.02, 1.78)], 48), pl2, "#E9CF92")
    co.parent = chapter
    [
        setattr(make_object(lathe([(r, 0), (r + 0.07, 0.06), (r, 0.12)], 48), pl2, "#CDAA62", (0, 0, z)), "parent", chapter)
        for r, z in ((2.4, 0.28), (1.7, 0.72), (1.0, 1.15))
    ]
if G == "seagull":
    seagull = empty()
    [
        setattr(make_object(m, pl2, c, p, rot=r), "parent", seagull)
        for m, c, p, r in (
            (block(1.3, (1.5, 0.75), (1.1, 0.5), 0.3), "#F8FAFD", (0, 0, 0.5), None),
            (block(1.15, (0.62, 0.55), (0.52, 0.45), 0.25), "#F8FAFD", (-1.35, 0, 1.3), None),
            (block(0.32, (0.5, 0.2), (0.35, 0.12), 0.06), "#F58A1F", (-2.15, 0, 1.62), None),
            (block(0.4, (0.8, 0.5), (0.6, 0.4), 0.1), "#9FB4CC", (1.75, 0, 1.0), None),
            (marble(0.13), "#16181F", (-1.72, 0.42, 2.0), None),
            (marble(0.13), "#16181F", (-1.72, -0.42, 2.0), None),
            (block(0.6, (0.12, 0.12), (0.12, 0.12), 0.02), "#F58A1F", (0, 0.3, 0), None),
            (block(0.6, (0.12, 0.12), (0.12, 0.12), 0.02), "#F58A1F", (0, -0.3, 0), None),
        )
    ]
    AI = []
    for s_ in (-1, 1):
        e = empty((0, s_ * 0.6, 1.5), seagull)
        o = make_object(brick(1.7, 2.4, 0.3, True), pl2, "#DCE6F1", (0.1, s_ * 1.2, 0))
        o.parent = e
        o = make_object(brick(1.2, 1.6, 0.3, False), pl2, "#3A4657", (0.3, s_ * 3.1, 0))
        o.parent = e
        AI.append((e, s_))
if G == "gifts":  # a pile of gifts, far too tall, on the folded roof
    CA = []
    z = 12.2
    for i, (w, l, h, c, r_) in enumerate(
        ((7, 8, 3.6, BLUE, YELLOW), (6, 6, 3.0, WHITE, RED), (5, 5, 3.6, SKY, WHITE), (4, 4, 2.4, RED, YELLOW), (3, 3, 2.4, YELLOW, BLUE))
    ):
        e = empty((29.4, 0, z), auto)
        CA.append((e, i))
        [
            setattr(make_object(m, pl2, k, p), "parent", e)
            for m, k, p in (
                (brick(w, l, h, False), c, (0, 0, 0)),
                (brick(w + 0.1, 1, h + 0.08, False), r_, (0, 0, 0)),
                (brick(1, l + 0.1, h + 0.08, False), r_, (0, 0, 0)),
            )
        ]
        z += h + 0.06
        if i == 4:
            [setattr(make_object(marble(0.62, 1.3, 0.6, 0.8), pl2, BLUE, (0, s_ * 0.7, h + 0.45)), "parent", e) for s_ in (-1, 1)]
# the final: tightened city, sea of bricks, first names standing above the roofs, the bride and groom on the jetty
if S.get("names"):
    n0, n1, m0, m1 = S["names"]
    XM = 1.5 * STEP_X
    EN_, ZN, YN = S["names_scale"], S["z_names"], 58.0
    ml = plastic(roughness=0.25, glow=0.72)
    CT = [Thread([(XM + S["x_names"] + x * EN_, YN - 1.6, ZN + y * EN_) for x, y in c], 0.85, glow=1.3) for c in S["contours"]]
    lg = np.r_[0, np.cumsum([len(c) for c in S["contours"]])] / sum(len(c) for c in S["contours"])
    LT0 = []
    x0 = min(p[0] for p in S["title"])
    x1 = max(p[0] for p in S["title"])
    for o, (x, y, w, c, e, _) in zip(LT, S["title"]):
        o.hide_render = True
        p = Vector((XM + S["x_names"] + x * EN_, YN + 1.4 - 1.9 * e, ZN + y * EN_))
        q = make_object(brick(w, 1, 0.8), ml, c, p, rot=(math.pi / 2, 0, 0))
        q.scale = (EN_, EN_, 2.4)
        LT0.append((q, p, (x - x0) / (x1 - x0) * 0.8 + 0.2 * rnd.random(), Vector((rnd.uniform(-30, 30), rnd.uniform(-60, -10), rnd.uniform(50, 90)))))
    # brick framework that carries the first names
    for xa in range(-34, 39, 12):
        x = XM + S["x_names"] + xa * EN_
        [make_object(brick(2, 2, 6, False), pl2, ("#2C6FD6", WHITE)[k % 2], (x, YN + 5, 6.0 * k)) for k in range(int((ZN - 14 * EN_) / 6))]
    for i in range(int(76 * EN_ / 8)):
        make_object(brick(8, 3, 1.6, True, seg=8), pl2, WHITE if i % 2 else SKY, (XM + S["x_names"] - 37 * EN_ + 8 * i, YN + 4, ZN - 14 * EN_ - 1))
    lum_ = [node(m, "BSDF_PRINCIPLED").inputs["Emission Strength"] for m in (glass, lum)]
    LU0 = [2.6, 5.0]
    sea_ = plastic(roughness=0.09)
    sea_b = plastic(roughness=0.05001)
    for i in range(-34, 116):
        for j in range(-62, -6):
            x, y = 6 * i + 3, 6 * j + 3
            if abs(x - XM) > 90 + 0.78 * (y + 470):
                continue
            o = make_object(
                brick(6, 6, 0.8, False, play=0.05),
                sea_ if (i * 5 + j * 3) % 4 else sea_b,
                rnd.choice(("#1E7BE0", "#2F8DEB", "#1A6FD2", "#2482E4", "#53AEF2")),
                (x, y, -0.1 + 0.35 * rnd.random()),
            )
            o.rotation_euler = (rnd.uniform(-0.022, 0.022), rnd.uniform(-0.022, 0.022), 0)
    for _ in range(420):
        make_object(
            brick(rnd.choice((1, 2, 3)), 1, 0.4),
            pl2,
            WHITE if rnd.random() < 0.7 else SKY,
            (XM + rnd.uniform(-280, 280), rnd.uniform(-330, -40), 0.95),
            rot=(0, 0, rnd.choice((0, 0, 0.5, -0.4))),
        )
    SPOTLIGHTS = [lamp((STEP_X * n + d, -70, 16), (STEP_X * n + d * 0.8, 30, 34), 14, 0, c) for n in range(4) for d, c in ((-34, "#FFE2B8"), (34, "#BFD8FF"))]
    P9, C9 = Vector(C2[-1][1]), Vector(C2[-1][2])
    dr = C9 - P9
    dr.z = 0
    dr.normalize()
    dd = dr.cross(Vector((0, 0, 1))).normalized()
    a_, d_, zq = S["jetty"]
    SO_ = P9 + dr * a_ + dd * d_
    SO_.z = zq
    BAL = empty(SO_)
    f_her, f_him = Figurine("her", "dress", False, BAL, (1.9, 0, 5.2), 1.12), Figurine("him", "suit", False, BAL, (-1.9, 0, 5.2), 1.12)
    for i in range(-5, 12):
        [
            setattr(make_object(brick(2, 4, 1.2, True), pl2, WHITE if (i // 2 + j) % 2 else SKY, (2 * i, 4 * j, -1.2 - 1.2 * n)), "parent", BAL)
            for j in range(-2, 2)
            for n in range(1 if j > -2 else 1)
        ]
    for i in range(-5, 12):
        [setattr(make_object(brick(2, 1, 1.2, True), pl2, RED if i % 2 else WHITE, (2 * i, y, -2.4)), "parent", BAL) for y in (5.4,)]
    lb = lamp((0, 0, 0), (0, 0, -1), 9, 9000, "#FFEBD2")
    lb.location = SO_ - dr * 24 - dd * 13 + Vector((0, 0, 17))
    lb.rotation_euler = (SO_ + Vector((0, 0, 7)) - lb.location).to_track_quat("-Z", "Y").to_euler()
    lc = lamp((0, 0, 0), (0, 0, -1), 8, 5200, "#8FB8FF")
    lc.location = SO_ + dr * 16 + dd * 16 + Vector((0, 0, 20))
    lc.rotation_euler = (SO_ + Vector((0, 0, 8)) - lc.location).to_track_quat("-Z", "Y").to_euler()
    FLOATING = []
    BASE = 90 - math.degrees(math.atan2(dr.x, dr.y)) if False else 0.0
    for i in range(130):  # small lanterns on the water
        x, y = XM + rnd.uniform(-300, 300), rnd.uniform(-330, -42)
        m = plastic(roughness=0.3, glow=0.01 + i * 1e-6)
        o = make_object(ball(4.4), m, rnd.choice(("#FFE3A0", "#FFD070", "#5DB4F2", "#F5F8FB")))
        o.scale = (0.46, 0.46, 0.40)
        FLOATING.append((o, node(m, "BSDF_PRINCIPLED").inputs["Emission Strength"], x, y, rnd.random()))


def names(t):
    for o, e, x, y, r in FLOATING:
        o.location = (x + 2 * math.sin(t * 0.5 + 6 * r), y, 2.2 + 0.4 * math.sin(t * 1.2 + 9 * r))
        e.default_value = 2.2 * smooth((t - 4.5 - 4 * r) / 0.6)
    for f, a, b_ in zip(CT, lg, lg[1:]):
        f.trace(0, (min(1, max(0, (t - n0) / (n1 - n0))) - a) / (b_ - a))
    for o, p, q, d in LT0:
        u = (t - m0 - q * (m1 - m0 - 0.8)) / 0.8
        hide(o, u <= 0)
        k = settle(u) if u < 1 else 0
        o.location = p + d * k
        o.rotation_euler = (math.pi / 2 + 2 * k, 1.5 * k, k) if 0 < u < 0.82 else (math.pi / 2, 0, 0)
    a, b_ = S["lights"]
    [setattr(e, "default_value", v * (0.12 + 0.88 * smooth((t - a) / (b_ - a)))) for e, v in zip(lum_, LU0)]
    [setattr(l.data, "energy", 26000 * smooth((t - a) / (b_ - a))) for l in SPOTLIGHTS]
    # they look at the first names, turn round, he kisses her on the cheek (she laughs, facing us), then both look at us
    g0, g1, g2, g3 = S["scene"]
    (r1,) = keys([(0, 262), (g0, 262), (g0 + 0.9, 118), (g1, 118), (g1 + 0.6, 136), (g2, 136), (g2 + 0.7, 100)], t)
    (r2,) = keys([(0, 278), (g0 + 0.2, 278), (g0 + 1.1, 62), (g1, 62), (g2, 62), (g2 + 0.7, 74)], t)
    k = keys([(0, 0), (g1, 0), (g1 + 0.6, 1), (g2, 1), (g2 + 0.7, 0.35)], t)[0]
    f_him.o.rotation_euler = (0, rad(-5) * k, rad(r1))
    f_her.o.rotation_euler = (0, 0, rad(r2))
    f_him.o.location = (-2.35 + 0.55 * k, -0.2 - 0.5 * k, 5.2)
    f_her.o.location = (2.25 - 0.1 * k, 0, 5.2)
    f_him.animate(t, "kiss" if g1 + 0.3 < t < g2 + 0.1 else ("laugh" if t > g3 else "smile"), 0.8)
    f_her.animate(t, "oh" if g1 + 0.45 < t < g1 + 0.95 else ("laugh" if t >= g1 + 0.95 else "smile"))
    f_him.head(
        keys([(0, 0), (g1, 0), (g1 + 0.6, -24), (g2, -24), (g2 + 0.7, 0)], t)[0],
        keys([(0, -14), (g0, -14), (g0 + 0.6, 0), (g1, 0), (g1 + 0.6, 6), (g2, 6), (g2 + 0.7, 0)], t)[0],
    )
    f_her.head(keys([(0, 0), (g1 + 0.5, 0), (g1 + 1, 8), (g2, 8), (g2 + 0.7, 0)], t)[0], keys([(0, -14), (g0 + 0.2, -14), (g0 + 0.8, 0)], t)[0], 9 * k)
    f_him.arm(-1, 20, 6)
    f_him.arm(1, *keys([(0, 20, 6), (g1, 20, 6), (g1 + 0.6, 55, -6), (g2, 55, -6), (g2 + 0.6, 20, 6)], t))
    f_her.arm(-1, 20, 6)
    f_her.arm(1, *keys([(0, 20, 6), (g3, 20, 6), (g3 + 0.5, 158, 20)], t))
    t > g3 + 0.5 and f_her.arm(1, 158, 20 + 15 * math.sin(t * 8.5))


if G == "boxes":  # brick tins tied to the red thread behind the car
    TINS = []
    for i, c in enumerate((YELLOW, SKY, WHITE, RED, BLUE, YELLOW)):
        e = empty((36.4, -4.5 + 1.8 * i, 3.4), auto)
        L_ = 9 + 4.2 * (i % 3) + 0.8 * i
        f = Thread([(L_ * u, 0, -2.0 * u - 0.8 * math.sin(math.pi * u)) for u in np.linspace(0, 1, 18)], 0.16, glow=0.25)
        f.o.parent = e
        g = empty((L_ + 1.1, 0, -2.0), e)
        for k in range(3):
            setattr(
                make_object(
                    lathe([(1.0, 0), (1.12, 0.08), (1.12, 0.86), (1.0, 0.94), (0.02, 0.95)], 24),
                    pl2,
                    c if k != 1 else WHITE,
                    (-1.4 + 0.96 * k, 0, 0),
                    rot=(0, rad(90), 0),
                ),
                "parent",
                g,
            )
        TINS.append((e, g, i))


def pos_auto(t):
    if t <= RT[0][0]:
        return RT[0][1]
    for (a, xa, va), (b, xb, vb) in zip(RT, RT[1:]):
        if t <= b:
            h = b - a
            s = (t - a) / h
            return (2 * s**3 - 3 * s * s + 1) * xa + (s**3 - 2 * s * s + s) * h * va + (3 * s * s - 2 * s**3) * xb + (s**3 - s * s) * h * vb
    return RT[-1][1]


if EVENING or NIGHTS:
    lf = lamp((0, 0, 0), (0, 0, -1), 14, 5200, "#FFE7C8")
    lf.parent = auto
    lf.location = (2, 26, 24)
    lf.rotation_euler = (Vector((19, 0, 13)) - Vector((2, 26, 24))).to_track_quat("-Z", "Y").to_euler()
base = update_sign if S.get("signboard") else update_piano if Q in ("piano", "wishes") else update


def update2(t):
    base(t)
    if RT:
        x = pos_auto(t)
        v = (pos_auto(t + 0.02) - pos_auto(t - 0.02)) / 0.04
        auto.location = (X0 + x, -24, 0.42 + 0.05 * math.sin(t * 21) * min(1, abs(v) / 20))
        auto.rotation_euler = (0, 0.008 * math.sin(t * 8.0), math.pi)
        bpy.context.view_layer.update()
        drive(t)
        road_thread.trace(0, (x - 35 - XA) / (XB - XA))
    else:
        v = 0
    if FC:
        a, b = S["thread"]
        FC.trace(0, smooth((t - a) / (b - a)))
    w = min(1, abs(v) / 25)
    her.o.rotation_euler = (rad(1.5) * math.sin(t * 5.3) * w, 0, 0)
    him.o.rotation_euler = (rad(1.5) * math.sin(t * 5.3 + 1) * w, 0, 0)
    steering_wheel.rotation_euler[2] = 0.18 * math.sin(t * 2.1) * w
    act(t, w)
    if S.get("names"):
        names(t)
    if C2:
        X = auto.location.x
        k = [(a[0], Vector(a[1]) + Vector((a[4] * X, 0, 0)), Vector(a[2]) + Vector((a[4] * X, 0, 0)), a[3]) for a in C2]
        p, c, f = flight(k, t)
        aim(p, c, f)
        cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
        cam.data.dof.aperture_fstop = S.get("aperture", 0.5)


def act(t, w):
    """positive yaw: the figurine turns its head towards the camera (+y side of the car)"""
    if G == "hat":
        a, b = 1.5, 2.55
        u = min(1, max(0, (t - a) / (b - a)))
        A = _in_car(19.4, -2.55, 17.5)
        B = _in_car(19.4, 2.55, 16.9)
        q = A.lerp(B, smooth(u))
        q += Vector((-9 * math.sin(math.pi * u), 0, 6.5 * math.sin(math.pi * u)))
        chapter.location = q
        chapter.rotation_euler = (0, rad(14 - 6 * u) * 1.0 + rad(60) * math.sin(math.pi * u), math.tau * 1.0 * smooth(u))
        him.animate(t, "laugh" if t < 1.45 else ("oh" if t < 2.7 else "laugh"), 0.4)
        her.animate(t, "smile" if t < 1.5 else ("oh" if t < 2.35 else "laugh"))
        y, p_ = keys([(0, 20, 0), (1.5, 24, 0), (2.0, 10, 24), (2.6, 55, 4), (4.2, 50, 2)], t)
        him.head(y, p_)
        y, p_ = keys([(0, 30, 0), (1.5, 30, 0), (1.9, 30, 22), (2.6, 48, 2), (4.2, 58, 0)], t)
        her.head(y, p_)
        (l,) = keys([(0, 20), (1.6, 20), (2.2, 165), (3.0, 160), (3.6, 30)], t)
        her.arm(1, l, 14)
        her.arm(-1, *keys([(0, 20, 5), (1.7, 20, 5), (2.3, 160, 8), (3.0, 155, 8), (3.6, 20, 5)], t))
    elif G == "gifts":
        for e, i in CA:
            d = 0.55 * math.sin(t * 3.1 - 0.35 * i) * w * (i / 4) ** 1.2 * 1.9
            e.location.x = 29.4 + d
            e.location.y = 0.6 * d * math.cos(t * 1.3)
            e.rotation_euler = (0, 0.05 * i * math.sin(t * 3.1 - 0.35 * i) * w, 0.12 * i)
        her.animate(t, "oh" if 1.0 < t < 2.2 else ("laugh" if t > 2.2 else "smile"))
        him.animate(t, "smile" if t < 2.2 else "laugh", 0.9)
        y, p_ = keys([(0, 35, 0), (0.9, 35, 0), (1.3, 105, 14), (2.1, 105, 16), (2.7, 45, 0)], t)
        her.head(y, p_)
        him.head(*keys([(0, 18, 0), (2.2, 18, 0), (2.8, 48, 0)], t))
        her.arm(1, *keys([(0, 20, 6), (2.3, 20, 6), (2.9, 160, 20)], t))
        t > 2.9 and her.arm(1, 160, 20 + 16 * math.sin((t - 2.9) * 9))
    elif G == "seagull":
        u = min(1, max(0, (t - 0.7) / 1.3))
        A = _in_car(19.4, -2.55, 16.85)
        seagull.location = A + Vector((-46 * (1 - smooth(u)), 14 * (1 - u), 24 * (1 - smooth(u)) ** 1.5))
        seagull.rotation_euler = (0, rad(-10) * math.sin(math.pi * u) + 0.05 * math.sin(t * 6), math.pi + rad(keys([(0, 0), (2.2, 0), (2.7, -50)], t)[0]))
        f_ = 34 * math.sin(t * 17) if u < 1 else 0
        for e, s_ in AI:
            e.rotation_euler = (rad(s_ * f_ if u < 1 else -s_ * 62), 0, 0)
            e.scale = (1, 1, 1) if u < 1 else (1, 0.55, 1)
        him.animate(t, "smile" if t < 1.9 else "oh")
        her.animate(t, "smile" if t < 2.1 else "laugh", 1.0)
        him.head(*keys([(0, 25, 0), (1.9, 25, 0), (2.2, 34, 14), (4, 40, 10)], t))
        her.head(*keys([(0, 45, 0), (1.9, 45, 0), (2.4, -40, 0), (3.3, 48, 0)], t))
        her.arm(1, *keys([(0, 20, 6), (3.2, 20, 6), (3.7, 158, 20)], t))
    elif G == "song":  # they sing at the top of their voices, heads moving in time
        b_ = math.tau * t / S.get("beat", 1.0)
        her.animate(t, "oh" if math.sin(2 * b_) > 0.1 else "laugh")
        him.animate(t, "laugh" if math.sin(2 * b_) > -0.1 else "oh")
        her.head(26 + 20 * math.sin(b_ / 2), -4 + 5 * math.sin(b_ * 2), 13 * math.sin(b_))
        him.head(12 + 18 * math.sin(b_ / 2 + 0.5), -4 + 5 * math.sin(b_ * 2), 12 * math.sin(b_))
        her.arm(1, 160, 14 + 18 * math.sin(b_))
        her.arm(-1, 160, 8 - 10 * math.sin(b_))
        him.arm(1, 62 + 8 * math.sin(b_ * 2), -4)
    elif G == "shoulder":  # she rests her head on his shoulder, he looks at her
        k = smooth((t - 0.7) / 0.8)
        her.animate(t, "smile" if t < 1.7 else "laugh")
        him.animate(t, "smile", 1.6)
        her.o.location.y = 2.55 - 0.85 * k
        her.head(40 - 10 * k, 0, -19 * k)
        him.head(*keys([(0, 14, 0), (1.3, 14, 0), (1.8, 52, 4)], t))
        her.arm(1, 24, 6)
    elif G == "boxes":
        for e, g, i in TINS:
            e.rotation_euler = (0, 0.05 + 0.16 * abs(math.sin(t * 7.3 + 1.7 * i)) * -1, 0.10 * math.sin(t * 3.1 + i))
            g.rotation_euler = (t * 9 + i, 0.3 * math.sin(t * 9 + i), 0.4 * math.sin(t * 6 + 2 * i))
        her.animate(t, "laugh")
        him.animate(t, "smile", 0.9)
        her.head(*keys([(0, 30, 0), (0.8, 30, 0), (1.4, 128, 6)], t))
        him.head(18 + 6 * math.sin(t))
        her.arm(1, 160, 18 + 16 * math.sin(t * 8.5))
        him.arm(1, *keys([(0, 62, -4), (1.2, 62, -4), (1.7, 160, 16)], t))
    else:
        her.animate(t, S.get("expression", "smile"))
        him.animate(t, S.get("expression", "smile"), 0.9)
        her.head(52 + 6 * math.sin(t))
        him.head(46 + 5 * math.sin(t * 0.8 + 1))
        her.arm(1, 158, 18 + 16 * math.sin(t * 8))


if "--module" not in sys.argv:
    render(update2)
