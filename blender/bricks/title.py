"""title.py: a title built of bricks on a large base plate.
Usage: blender -b -P title.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {width (width), top (height), pieces: [(x, y, w, color, level, order 0..1)], duration (duration), pose_end (end of the placing)}"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_toolbox import *

world(background="#1467D8", strength=0.55)
lamp((-40, -45, 60), (0, 0, 0), 26, 52000)
lamp((45, 30, 40), (0, 0, 0), 30, 16000, "#BFE0FF")
L, HH = S["width"], S["height"]
make_object(plate(L + 60, HH + 50), plastic(), BLUE)
pl = plastic()
P = []
rnd = random.Random(4)
for x, y, w, c, e, q in S["pieces"]:
    P.append((make_object(brick(w, 1, 0.8), pl, c, (x, y, e * 0.8)), x, y, e * 0.8, q, rnd.uniform(9, 15), rnd.uniform(-0.25, 0.25)))
T, F = S["duration"], S["pose_end"]
K = [(0, (-46, -44, 26), (-22, 2, 0), 40), (F * 0.95, (2, -62, 88), (0, -1, 0), 42), (T, (0, -36, 112), (0, 0, 0), 43)]


def update(t):
    for o, x, y, z, q, h, r in P:
        u = (t - 0.15 - q * (F - 0.9)) / 0.62
        k = settle(u)
        o.location = (x, y, z + h * k)
        o.rotation_euler = (0, 0, r * max(0, k) if u < 0.8 else 0)
        hide(o, u <= 0)
    aim(*path(K, t))


render(update)
