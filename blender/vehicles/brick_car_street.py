"""brick_car_street.py: red retro convertible built of bricks: it drives down a blue brick street and stops framed exactly like the real car.
Usage: blender -b -P brick_car_street.py -- scenario.json out_dir i0 i1 W H samples [--redo]   (arguments read by brick_toolbox)
Scenario S = {duration, monte (end of the assembly, 0 = already assembled), drives (departure), fin: {front_wheel: (u, v), rear_wheel: (u, v)} centers of the front and rear wheels in the photo, as fractions of the picture}. Front of the car toward the left (-x)."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../bricks")
from brick_toolbox import *

world(top="#E4F3FF", bottom="#7FBDEB", background="#7CC4F5", strength=0.85)
lamp((-40, -60, 70), (15, 0, 0), 0.06, 3.2, "#FFF6E6", "SUN")
from convertible import *

# ---------- the street
ru = []
ground = make_object(plate(220, 14, seg=8), pl, "#8FB9DA", (40, 0, -0.02))
tr = make_object(plate(220, 18, seg=8), pl, "#CFE8FA", (40, 17, 0.5))
av = make_object(plate(220, 16, seg=8), pl, "#CFE8FA", (40, -17, 0.3))


def house(x0, w, et, c1, c2, r):
    for e in range(et):
        for k in range(8):
            z = 0.5 + (e * 8 + k) * 1.2
            for i in range(0, w, 2):
                window = 2 <= k <= 5 and any(a <= i < a + 2 for a in ((2, w - 4) if w > 6 else (2,)))
                y = 24
                if window:
                    make_object(brick(2, 1, 1.2, False), plastic(roughness=0.05, glow=0.15), "#DDF1FF", (x0 + i + 1, y + 0.5, z))
                else:
                    make_object(brick(2, 2, 1.2, k == 7), pl, c2 if k == 7 else c1, (x0 + i + 1, y, z))
        if e:
            [make_object(brick(1, 1, 0.8), pl, WHITE, (x0 + i + 0.5, y - 2, 0.5 + e * 8 * 1.2 + 0.8)) for i in range(1, w - 1, 2)]
            make_object(brick(w - 2, 3, 0.4), pl, c2, (x0 + w / 2, y - 1.5, 0.5 + e * 8 * 1.2))
    for i in range(r):
        make_object(brick(w - 2 * i if w - 2 * i > 1 else 2, 3, 1.2), pl, c2, (x0 + w / 2, 24.5, 0.5 + et * 8 * 1.2 + i * 1.2))


CO = [("#5DB4F2", WHITE), (WHITE, BLUE), ("#2C86E8", WHITE), (PALE, BLUE), ("#8CCBF6", WHITE), (BLUE, WHITE)]
x = -60
while x < 130:
    w = rnd.choice((8, 10, 8))
    house(x, w, rnd.choice((2, 3, 3, 4)), *CO[int((x + 60) // 9) % 6], rnd.choice((1, 2, 3)))
    x += w
for x in range(-50, 130, 17):  # palm trees
    for k in range(9):
        make_object(brick(1, 1, 1.2, k == 8), pl, "#9A6B3F" if k % 2 else "#B98552", (x + 0.12 * k, 16, 0.5 + 1.2 * k))
    for a in range(7):
        for s in range(5):
            make_object(
                brick(1, 1, 0.4),
                pl,
                "#2E9B57" if s % 2 else "#3DB46A",
                (x + 1 + (s + 0.6) * math.cos(a * math.tau / 7), 16 + (s + 0.6) * math.sin(a * math.tau / 7), 11.4 + 0.35 * s - 0.17 * s * s),
                rot=(0, 0, a * math.tau / 7),
            )
T, M, RO, (ua, va), (ur, vr) = S["duration"], S["rise"], S["drives"], S["end"]["front_wheel"], S["end"]["rear_wheel"]
DX = -70.0  # distance travelled
f = 60.0
width = (RB - RA) / (ur - ua)
Df = width * f / 36
cx = RA + (0.5 - ua) * width
cz = ZR + ((va + vr) / 2 - 0.5) * width * 9 / 16
yR = -7.4  # final camera: wheels exactly where they are in the photo
end = (Vector((cx, yR - Df, cz + 2.2)), Vector((cx, yR, cz + 0.0)))
K = [(0, (-30, -42, 26), (15, 0, 3), 40), (M, (6, -58, 15), (17, 0, 6), 40), (RO + 0.3, (-4, -62, 11), (15, 0, 6), 42), (T - 0.35, *end, f)]
KA = [(0, (30, -60, 8), (44, 0, 6), 34), (T - 0.55, *end, f)]


def update(t):
    a = min(1.0, max(0.0, (t - RO) / (T - 0.4 - RO)))
    s = 1 - (1 - a) ** 2.6 if M <= 0 else (a * a * (3 - 2 * a) * 0.5 + smooth(a) * 0.5)
    auto.location = (-DX * (1 - s) if M <= 0 else DX * s, 0, 0)
    auto.rotation_euler = (0, 0.010 * math.sin(max(0, t - RO) * 7) * a * (1 - a) * 4, 0)
    bpy.context.view_layer.update()
    assemble(t, 0.1, M)
    drive(t, 0.1, M)
    if M <= 0:
        p, c, fo = path(KA, t)
        aim(p, c, fo)
    else:
        p, c, fo = path(K, t)
        v = Vector((auto.location.x, 0, 0))
        aim(Vector(p) + v, Vector(c) + v, fo)


render(update)
