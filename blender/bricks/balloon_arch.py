"""balloon_arch.py: a balloon arch made of bricks, built balloon by balloon exactly over the photo; at the end every piece turns into the photo.
Usage: blender -b -P balloon_arch.py -- scenario.json out_dir i0 i1 W H samples [--refaire]   (arguments read by brick_toolbox)
Scenario S = {photo, ap, ballons: [(u, v, radius/width, color, order)], fond: colors[ny][nx], nx, ny, duree (duration), pose (end of the placing), net (start of the change to the photo)}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

nx, ny, T = S["nx"], S["ny"], S["duree"]
monde(haut="#DCEEFF", bas="#2F7CD8", fond=BLEU, force=0.6)
lampe((-50, 40, 70), (0, 0, 0), 24, 60000)
lampe((60, -30, 50), (0, 0, 0), 40, 22000, "#BFE0FF")
m = plastique(S["photo"])
rnd = random.Random(3)
P, B = [], []
me = brique(1, 1, 0.8, seg=12)
for j in range(ny):
    for i in range(nx):
        P.append((objet(me, m, S["fond"][ny - 1 - j][i], (i + 0.5 - nx / 2, j + 0.5 - ny / 2, -0.8)), i, j, lin(S["fond"][ny - 1 - j][i]), rnd.random()))
f = 50.0
D = nx / 36 * f
R0 = 4.4
bo = boule(R0)
for u, v, r, c, q in S["ballons"]:
    z = 2.0 + 2.2 * r * nx / R0 * 0.8
    k = (D - z) / D
    x, y = (u - 0.5) * nx * k, (0.5 - v) * ny * k
    s = r * nx * k / R0
    o = objet(bo, m, c, (x, y, z))
    o.scale = (s, s, s)
    B.append((o, x, y, z, lin(c), q, u, v, Euler((rnd.uniform(-0.5, 0.5), rnd.uniform(-0.5, 0.5), rnd.random() * 6)), s))
K = [(0, (-26, -24, 24), (-12, -4, 2), 34), (S["pose"], (0, -0.01, D), (0, 0, 0), f)]


def maj(t):
    if t < S["pose"] * 0.999:
        vise(*chemin(K, t), haut=(0, 1, 0.25))
    else:
        vise((0, 0, D), (0, 0, 0), f, (0, 1, 0))
    net = lambda u, v, r=0: lisse((t - S["net"] - (u * 0.75 + v * 0.25) * (T - S["net"] - 0.75) - r * 0.1) / 0.5)
    for o, i, j, c, r in P:
        o.color = (*c, 1 - net(i / nx, 1 - j / ny, r))
    for o, x, y, z, c, q, u, v, e, s in B:
        w = (t - 0.1 - q * (S["pose"] - 0.9)) / 0.6
        k = pose(w)
        cache(o, w <= 0)
        o.location = (x, y, z + 14 * k)
        o.rotation_euler = Euler((e.x + 1.2 * max(0, k), e.y, e.z))
        o.color = (*c, 1 - net(u, v))


rendre(maj)
