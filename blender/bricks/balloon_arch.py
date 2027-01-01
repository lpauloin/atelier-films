"""balloon_arch.py: a balloon arch made of bricks, built balloon by balloon exactly over the photo; at the end every piece turns into the photo.
Usage: blender -b -P balloon_arch.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {photo, ap, balloons: [(u, v, radius/width, color, order)], background: colors[ny][nx], nx, ny, duration, settle (end of the placing), sharp (start of the change to the photo)}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

nx, ny, T = S["nx"], S["ny"], S["duration"]
world(top="#DCEEFF", bottom="#2F7CD8", background=BLUE, strength=0.6)
lamp((-50, 40, 70), (0, 0, 0), 24, 60000)
lamp((60, -30, 50), (0, 0, 0), 40, 22000, "#BFE0FF")
m = plastic(S["photo"])
rnd = random.Random(3)
P, B = [], []
me = brick(1, 1, 0.8, seg=12)
for j in range(ny):
    for i in range(nx):
        P.append(
            (
                make_object(me, m, S["background"][ny - 1 - j][i], (i + 0.5 - nx / 2, j + 0.5 - ny / 2, -0.8)),
                i,
                j,
                lin(S["background"][ny - 1 - j][i]),
                rnd.random(),
            )
        )
f = 50.0
D = nx / 36 * f
R0 = 4.4
bo = ball(R0)
for u, v, r, c, q in S["balloons"]:
    z = 2.0 + 2.2 * r * nx / R0 * 0.8
    k = (D - z) / D
    x, y = (u - 0.5) * nx * k, (0.5 - v) * ny * k
    s = r * nx * k / R0
    o = make_object(bo, m, c, (x, y, z))
    o.scale = (s, s, s)
    B.append((o, x, y, z, lin(c), q, u, v, Euler((rnd.uniform(-0.5, 0.5), rnd.uniform(-0.5, 0.5), rnd.random() * 6)), s))
K = [(0, (-26, -24, 24), (-12, -4, 2), 34), (S["settle"], (0, -0.01, D), (0, 0, 0), f)]


def update(t):
    if t < S["settle"] * 0.999:
        aim(*path(K, t), up=(0, 1, 0.25))
    else:
        aim((0, 0, D), (0, 0, 0), f, (0, 1, 0))
    sharp = lambda u, v, r=0: smooth((t - S["sharp"] - (u * 0.75 + v * 0.25) * (T - S["sharp"] - 0.75) - r * 0.1) / 0.5)
    for o, i, j, c, r in P:
        o.color = (*c, 1 - sharp(i / nx, 1 - j / ny, r))
    for o, x, y, z, c, q, u, v, e, s in B:
        w = (t - 0.1 - q * (S["settle"] - 0.9)) / 0.6
        k = settle(w)
        hide(o, w <= 0)
        o.location = (x, y, z + 14 * k)
        o.rotation_euler = Euler((e.x + 1.2 * max(0, k), e.y, e.z))
        o.color = (*c, 1 - sharp(u, v))


render(update)
