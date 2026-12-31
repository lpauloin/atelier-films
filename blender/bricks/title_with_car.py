"""title_with_car.py: THE TITLE. Skimming the studs, the convertible crosses the blue plate; the red thread it unreels runs
off to write the two first names, and the bricks fill them in.

Usage (the arguments are read by brick_toolbox.py; 1 unit = 1 stud; times in seconds):
    blender -b -P title_with_car.py -- scenario.json out/ i0 i1 W H samples [--redo]

Scenario keys:
    "duration"     duration
    "pieces"    the bricks of the names; "contours": their outlines, drawn by the thread
    "thread"       [a, b]: when the thread writes; "built": [a, b]: when the bricks fill the names
    "raised"    [d0, d1]: when the names stand up
"""

import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLA = HERE
sys.path[:0] = [HERE, BLA]
from figurines import *
from convertible import auto, assemble, drive, P as CAR

rnd = random.Random(2)
pl = plastic(roughness=0.22)
T = S["duration"]
world(top="#D8ECFB", bottom="#3E8FE0", background="#1450BE", strength=0.55, horizon="#3F8CEC")
lamp((-70, -60, 90), (0, 0, 0), 30, 90000, "#FFF1DC")
lamp((80, 60, 60), (0, 0, 0), 40, 30000, "#BBD8FF")
table = plate(48, 48, seg=12)
[make_object(table, pl, "#1467D8", (48 * i, 48 * j, 0)) for i in range(-5, 6) for j in range(-3, 8)]
P = S["pieces"]
E = 1.5
YT = 34.0
her, him, steering_wheel = install(auto, CAR, "dress", "suit")
ROAD_Y = -35.0
xs = [p[0] for p in P]
m0, m1 = S["built"]
f0, f1 = S["thread"]
PI = []
for x, y, w, c, e, _ in P:
    PI.append(
        (
            make_object(brick(w, 1, 1.2), pl, c, (x * E, y * E + YT, 0.02 + 1.8 * e)),
            0.8 * (x - min(xs)) / (max(xs) - min(xs)) * 0.55 + 0.35 * (1 - (y + 26) / 52) + 0.1 * rnd.random(),
            Vector((rnd.uniform(-8, 8), rnd.uniform(-14, 4), rnd.uniform(24, 40))),
        )
    )
    PI[-1][0].scale = (E, E, 1.5)
YB = min(p[1] for p in P) * E + YT - 1
SIGN = empty((0, YB, 0))
PI = [(o, o.location - Vector((0, YB, 0)), q, d) for o, q, d in PI]
[setattr(o, "parent", SIGN) for o, *_ in PI]
CT = [Thread([(x * E, y * E + YT - YB, 0.75) for x, y in c], 0.30, glow=0.5) for c in S["contours"]]
[setattr(f.o, "parent", SIGN) for f in CT]
av = lamp((-10, -110, 30), (0, 10, 40), 50, 0, "#FFF4E4")
D0, D1 = S["raised"]
n = [len(c) for c in S["contours"]]
lg = np.r_[0, np.cumsum(n)] / sum(n)
FR = Thread([(-150 + 0.5 * i, ROAD_Y + 0.8 * math.sin(i * 0.09), 0.55) for i in range(600)], 0.30, glow=0.4)
d0 = S["contours"][0][0]
A, B = (0.0, ROAD_Y, 0.55), (d0[0] * E, d0[1] * E + YT, 0.75)
heart = [(o, p) for o, p, q, d in PI if tuple(round(c, 2) for c in o.color[:3]) == tuple(round(c, 2) for c in lin(RED))]


def update(t):
    s = min(1, t / 5.2)
    x = -92 + 112 * (1 - (1 - s) ** 1.7)
    auto.location = (x, ROAD_Y, 0.05 + 0.05 * math.sin(t * 20) * (s < 1))
    swerve = smooth((t - D0 + 0.3) / 1.5)
    auto.location.y -= 5 * swerve
    auto.rotation_euler = (0.03 * math.sin(math.pi * swerve), 0, math.pi - rad(36) * swerve)
    bpy.context.view_layer.update()
    drive(t)
    assemble(t, 0, 0)
    FR.trace(0, (x - 34 + 150) / 299.5)
    v = min(1, max(0, (t - f0) / (f1 - f0)))
    for f, a, b_ in zip(CT, lg, lg[1:]):
        f.trace(0, (v - a) / (b_ - a))
        hide(f.o, v <= a)
    for o, p, q, d in PI:
        u = (t - m0 - min(1, q) * (m1 - m0 - 0.65)) / 0.65
        hide(o, u <= 0)
        k = settle(u) if u < 1 else 0
        o.location = p + d * k
        o.rotation_euler = (1.4 * k, -1.1 * k, k) if 0 < u < 0.82 else (0, 0, 0)
    k = smooth((t - D0) / (D1 - D0))
    SIGN.rotation_euler = (rad(80) * k + 0.02 * math.exp(-3 * max(0, t - D1)) * math.sin(9 * (t - D1)) * (t > D1), 0, 0)
    SIGN.location = (-19 * k, YB + 42 * k, 1.2 * k)
    av.data.energy = 70000 * k
    b1 = 1 + 0.06 * max(0, math.sin((t - m1) * math.tau / 1.2)) * (t > m1)
    [setattr(o, "scale", (E, E, 1.5 * b1)) for o, p in heart]
    her.animate(t, "laugh" if t > D1 - 0.4 else ("oh" if 4.6 < t < 6.2 else "smile"))
    him.animate(t, "laugh" if t > D1 else "smile", 0.8)
    her.head(*keys([(0, 50, 0), (3.4, 50, 0), (4.4, -52, -6), (D1 - 0.5, -46, -10), (D1 + 0.1, 24, -4)], t))
    him.head(*keys([(0, 30, 0), (3.8, 30, 0), (4.8, -50, -6), (D1 - 0.3, -46, -10), (D1 + 0.5, 14, -4)], t))
    her.arm(1, *keys([(0, 20, 6), (D1, 20, 6), (D1 + 0.5, 160, 22)], t))
    t > D1 + 0.5 and her.arm(1, 160, 22 + 15 * math.sin(t * 9))
    X = auto.location.x
    K = [
        (0, (X + 22, -62, 6), (X - 14, ROAD_Y, 10), 38),
        (2.2, (X + 14, -66, 14), (X - 18, ROAD_Y, 11), 42),
        (6.2, (-6, -118, 84), (0, 9, 0), 34),
        (D0 - 0.2, (-4, -118, 82), (0, 9, 0), 34),
        (D1 + 0.3, (17, -78, 18.5), (-6, 0, 28.5), 25),
        (T, (14, -74, 18), (-6, 0, 28.5), 25),
    ]
    p, c, f = path(K, t)
    aim(p, c, f)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(c) - Vector(p)).length
    cam.data.dof.aperture_fstop = 1.2 + 4 * smooth((t - 3) / 3)


render(update)
