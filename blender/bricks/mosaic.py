"""mosaic.py: the photo is born as a mosaic: nx × ny square studded pieces, in the average color of the photo, then each one becomes the real piece of the photo (exact on-screen match).
Usage: blender -b -P mosaic.py -- scenario.json out_dir i0 i1 W H samples [--refaire]   (arguments read by brick_toolbox)
Scenario S = {photo, couleurs[ny][nx] (#rrggbb), nx, ny, duree (duration), pose (end of the placing), net (start of the sharpening), mer (swell of blue bricks at the start), voilier (sailboat)}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

nx, ny, T = S["nx"], S["ny"], S["duree"]
mer = S.get("mer", 0)
monde(fond="#5DB4F2" if mer else "#1467D8", force=0.7)
lampe((-60, 10, 70), (0, 0, 0), 30, 90000 * S.get("lum", 1.0))
lampe((60, -50, 50), (0, 0, 0), 40, 30000, "#CFE8FF")
m = plastique(S["photo"])
g = 0 if not mer else 1
X0, X1 = (-14, nx + 14) if mer else (0, nx)
Y0, Y1 = (-4, ny + 34) if mer else (0, ny)
rnd = random.Random(2)
P = []
me = brique(1, 1, 1.2, seg=16)
bleus = ["#0F4FB4", "#1467D8", "#2C86E8", "#5DB4F2"]
for j in range(Y0, Y1):
    for i in range(X0, X1):
        dans = 0 <= i < nx and 0 <= j < ny
        c = lin(S["couleurs"][ny - 1 - j][i]) if dans else lin("#1467D8")
        x, y = i + 0.5 - nx / 2, j + 0.5 - ny / 2
        o = objet(me, m, "#FFFFFF", (x, y, -1.2))
        P.append((o, x, y, c, lin(rnd.choice(bleus)), dans, rnd.random()))
f = 50.0
D = nx / 36 * f
ortho = (0, 0, D)
if mer:
    K = [
        (0, (-16, -ny * 0.62, 7.5), (4, ny * 0.5, 2), 34),
        (S["pose"] * 0.5, (-6, -ny * 0.66, 13), (4, ny * 0.3, 0), 34),
        (S["pose"], (0, -0.01, D), (0, 0, 0), f),
    ]
else:
    K = [(0, (-nx * 0.06, -ny * 0.5, 15), (-nx * 0.05, -ny * 0.02, 0), 34), (S["pose"], (0, -0.01, D), (0, 0, 0), f)]
bat = []
if not mer:
    objet(plaque(nx + 40, ny + 40), plastique(), BLEU, (0, 0, -1.2))
if mer:  # small white and blue sailboat, built of bricks
    pl = plastique()
    for z, a, w, l, c in (
        (0, 0, 7, 3, BLANC),
        (1.2, 0, 8, 3, BLEU),
        (2.4, 0, 8, 3, BLANC),
        (3.6, 0.5, 1, 1, "#8A5A33"),
        (4.8, 0.5, 1, 1, "#8A5A33"),
        (6, 0.5, 1, 1, "#8A5A33"),
        (7.2, 0.5, 1, 1, "#8A5A33"),
        (8.4, 0.5, 1, 1, "#8A5A33"),
        (9.6, 0.5, 1, 1, "#8A5A33"),
        (10.8, 0.5, 1, 1, "#8A5A33"),
    ):
        bat.append((objet(brique(w, l, 1.2), pl, c), a, 0, z))
    for k in range(6):
        w = 6 - k
        bat.append((objet(brique(w, 1, 1.2), pl, BLANC if k % 2 == 0 else CIEL), 1.02 + w / 2, 0, 3.7 + 1.2 * k))
    for k in range(4):
        w = 4 - k
        bat.append((objet(brique(w, 1, 1.2), pl, ROUGE), 0.02 - w / 2, 0, 3.7 + 1.2 * k))


def houle(x, y, t):
    return 1.5 * math.sin(x * 0.16 + t * 1.5) * math.cos(y * 0.13 - t * 1.1) + 0.8 * math.sin(x * 0.07 - y * 0.17 + t * 1.9)


def maj(t):
    vise(*chemin(K, t), haut=(0, 1, 0) if t >= S["pose"] * 0.999 else (0, 0.02, 1))
    a = lisse(t / (S["pose"] * 0.9))
    calme = 1 - lisse((t - S["pose"] * 0.45) / (S["pose"] * 0.5))
    if t >= S["pose"] * 0.999:
        vise((0, 0, D), (0, 0, 0), f, (0, 1, 0))
    for o, x, y, c, b, dans, r in P:
        v = (x / nx + 0.5) * 0.75 + (y / ny + 0.5) * 0.25
        if mer:
            z = houle(x, y, t) * calme if calme > 0 else 0
            k = lisse((t - S["pose"] * 0.42 - v * S["pose"] * 0.3) / 0.55) if dans else 0
            z = round(z / 0.2) * 0.2 * 0.0 + z
            q = [b[i] + (c[i] - b[i]) * k for i in range(3)]
            o.location.z = -1.2 + z
        else:
            u = (t - 0.05 - v * S["pose"] * 0.55 - r * 0.25) / 0.6
            o.location.z = -1.2 + 11 * pose(u)
            cache(o, u <= 0)
            q = c
        n = lisse((t - S["net"] - v * (T - S["net"] - 0.75)) / 0.6) if dans else 0
        o.color = (*q, 1 - n)
        if n > 0:
            o.location.z = -1.2 - 0.0 * n
    for o, X, Y, Z in bat:
        e = max(0.0, t - S["pose"] * 0.3) / (S["pose"] * 0.6)
        bx = -20 + 5.5 * t + 75 * min(1.2, e) ** 2
        by = -2 + 1.0 * t
        z = houle(bx, by, t) * calme
        r = 0.10 * math.sin(t * 1.4) * calme
        R = Matrix.Rotation(r, 3, "Y") @ Matrix.Rotation(0.18, 3, "Z")
        p = R @ Vector((X, Y, Z))
        o.location = (bx + p.x, by + p.y, z - 0.4 + p.z)
        o.rotation_euler = R.to_euler()
        cache(o, t > S["pose"] * 0.95)


rendre(maj)
