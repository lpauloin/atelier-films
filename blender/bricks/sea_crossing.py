# crossing from Saigon to Oléron (executed inside thread_to_bricks.py, never on its own): the thread traces the road over the sea, the bricks lay it just in
# front of the wheels; the night of Saigon turns into the day of Oléron
# scenario keys read here: "journey" [start, end], "day" [a, b], "cam"
XD, XF = -400.0, 14.0


def street(u):
    x = XD + (XF - XD) * u
    a = min(1, u / 0.10) * min(1, (1 - u) / 0.16)
    a = a * a * (3 - 2 * a)
    return Vector((x, -52 + a * (30 * math.sin((x + 400) / 52.0) + 8 * math.sin((x + 400) / 23.0)), 0))


NP = 2600
PT = [street(i / NP) for i in range(NP + 1)]
LG = np.r_[0, np.cumsum([(b_ - a).length for a, b_ in zip(PT, PT[1:])])]
LT = float(LG[-1])


def au(s):
    s = min(LT, max(0, s))
    i = min(NP - 1, max(0, int(np.searchsorted(LG, s) - 1)))
    w = (s - LG[i]) / (LG[i + 1] - LG[i])
    d = (PT[min(NP, i + 6)] - PT[max(0, i - 6)]).normalized()
    return PT[i].lerp(PT[i + 1], w), d


for i in range(-84, 24):  # the sea, already there
    for j in range(-23, 18):
        make_object(
            brick(6, 6, 0.8, False, play=0.04), water, rnd.choice(("#1E7BE0", "#2F8DEB", "#1A6FD2", "#53AEF2")), (6 * i + 3, 6 * j + 3, 0.22 * rnd.random())
        )
for _ in range(620):
    make_object(brick(rnd.choice((1, 2, 3)), 1, 0.4), pl, WHITE, (rnd.randint(-480, 130), rnd.randint(-130, 95), 0.95))
ROADWAY = []
pi_ = plastic(roughness=0.24)
for n in range(int(LT / 2)):  # deck: planks 2 studs wide, kerbs, piers
    s = 2 * n + 1
    p_, d = au(s)
    an = math.atan2(d.y, d.x)
    nx_ = Vector((-d.y, d.x, 0))
    v = rnd.uniform(-1, 1)
    ROADWAY.append((make_object(brick(2, 14, 0.8, False, play=0.03), pi_, "#AFC4DA" if n % 2 else "#9FB7D2"), p_ + Vector((0, 0, 2.4)), an, s, v))
    for c in (-1, 1):
        ROADWAY.append(
            (make_object(brick(2, 1, 1.2, True, seg=8), pi_, (RED if (n // 2) % 2 else WHITE)), p_ + nx_ * 7.5 * c + Vector((0, 0, 2.4)), an, s, v + c)
        )
    if n % 7 == 3:
        [ROADWAY.append((make_object(brick(2, 2, 2.4, False), pi_, WHITE), p_ + nx_ * 5 * c + Vector((0, 0, 0.1)), an, s, v)) for c in (-1, 1)]
FD = Thread([(q.x, q.y, 3.42) for q in PT[::4]], 0.36, glow=0.45)
# Saigon behind: towers with lit windows, a quay
pane = plastic(roughness=0.1, glow=2.4)
for k in range(30):
    for a, b_, h, w in (
        (-470, -30, 30, 12),
        (-466, -10, 24, 9),
        (-462, 12, 20, 10),
        (-472, -72, 22, 12),
        (-468, -92, 16, 11),
        (-476, 34, 17, 12),
        (-480, -50, 13, 14),
        (-464, -112, 11, 12),
        (-474, 56, 12, 12),
        (-460, 76, 9, 11),
    ):
        if k < h:
            q = w - (k > h * 0.7) * 2
            make_object(
                brick(q, q, 3.5, k == h - 1, seg=8), pl, ("#2C6FD6", "#0F55B8", "#5DB4F2", "#F5F8FB")[(a + k // 2) % 4 if k % 5 else 3], (a, b_, 0.6 + 3.6 * k)
            )
            if k % 5:
                for m_ in range(int(q / 3)):
                    rnd.random() < 0.62 and make_object(
                        brick(0.4, 1.8, 2.2, False),
                        pane,
                        rnd.choice(("#FFD98C", "#FFE9B8", "#BFE0FF")),
                        (a + q / 2 + 0.1, b_ - q / 2 + 1.8 + 3 * m_, 1.2 + 3.6 * k),
                    )
for i in range(4):
    make_object(brick(24, 60, 2.4, True, seg=8), pl, "#8CCBF6" if i % 2 else WHITE, (-430, -142 + 60 * i, 0.1))
KEY_LIGHTS = [o for o in sc.collection.objects if o.type == "LIGHT" and o.data.type == "AREA"]
KEY_ENERGIES = [o.data.energy for o in KEY_LIGHTS]
make_object(brick(1600, 1600, 0.1, False), water, "#2A80E0", (-200, 300, 0.06))
w_ = sc.world.node_tree
ramps = [n for n in w_.nodes if n.type == "VALTORGB"]
backgrounds = [n for n in w_.nodes if n.type == "BACKGROUND"]
sun = lamp((-60, -90, 90), (0, 0, 0), 0.1, 0, "#FFF2DC", "SUN")
headlights = [lamp((0, 0, 0), (0, 0, -1), 1, 0, "#FFE9BF", "SPOT") for _ in (0, 1)]
for l_, y in zip(headlights, (-5.9, 5.9)):
    l_.data.spot_size = 1.0
    l_.data.spot_blend = 0.8
    l_.parent = auto
    l_.location = (-1, y, 6)
    l_.rotation_euler = Vector((-1, 0, -0.2)).to_track_quat("-Z", "Y").to_euler()
near_lamp = lamp((0, 0, 0), (0, 0, -1), 14, 0, "#FFE7C8")
near_lamp.parent = auto
near_lamp.location = (2, 26, 24)
near_lamp.rotation_euler = (Vector((19, 0, 13)) - Vector((2, 26, 24))).to_track_quat("-Z", "Y").to_euler()
blend = lambda a, b_, k: (*[x + (y - x) * k for x, y in zip(lin(a), lin(b_))], 1.0)
from convertible import wheels as wheels_


def update_crossing(t):
    a, b_ = S["journey"]
    u = min(1, max(0, (t - a) / (b_ - a)))
    s = 24 + (LT - 24) * (1 - (1 - u) ** 1.35 if u < 1 else 1)
    M, d = au(s)
    A, _ = au(s - 36)
    d = (M - A).normalized()
    auto.location = (M.x, M.y, 3.25 + 0.05 * math.sin(t * 19) * (u < 1))
    auto.rotation_euler = (0, 0, math.atan2(d.y, d.x) + math.pi)
    bpy.context.view_layer.update()
    drive(0)
    assemble(t, 0, 0)
    for r, X_, y in wheels_:
        for n, o in enumerate(r):
            if n < 3:
                o.rotation_euler[1] = -s / 3.2
            else:
                b2 = s / 3.2 + n * math.tau / 5
                o.location.x = X_ + 1.32 * math.cos(b2)
                o.location.z = 3.2 + 1.32 * math.sin(b2) - 0.15
    j = smooth((t - S["day"][0]) / (S["day"][1] - S["day"][0]))
    E = ramps[0].color_ramp.elements
    E[0].color, E[1].color = blend("#12327E", "#7DBBF0", j), blend("#3E74D6", "#E6F4FF", j)
    backgrounds[0].inputs[1].default_value = 0.42 + 0.30 * j
    if len(ramps) > 1:
        E = ramps[1].color_ramp.elements
        E[0].color, E[1].color = blend("#2F62CC", "#D6EEFF", j), blend("#081A55", "#64B2EE", j)
    sun.data.energy = 0.35 + 2.1 * j
    [setattr(o.data, "energy", e_ * (1 - 0.88 * j)) for o, e_ in zip(KEY_LIGHTS, KEY_ENERGIES)]
    [hide(o, True) for o in RAFT.children]
    near_lamp.data.energy = 5200 * (1 - 0.6 * j)
    for l_ in headlights:
        l_.data.energy = 70000 * (1 - j)
    for o, p_, an, q, v in ROADWAY:  # each plank springs out of the sea and tips into place, a few studs ahead of the wheels
        k = (s + 34 + 3 * v - q) / 20
        hide(o, k <= 0)
        if k >= 1:
            o.location = p_
            o.rotation_euler = (0, 0, an)
        elif k > 0:
            e = 1 - k
            h = math.sin(math.pi * k)
            o.location = p_ + Vector((d.x * 10 * e * e, d.y * 10 * e * e, -4 * e * e + 11 * h * e))
            o.rotation_euler = (1.5 * e * v, -3.0 * e, an + 0.5 * e * v)
    FD.trace(0, (s + 95) / LT)
    x = d.cross(Vector((0, 0, 1)))
    her.animate(t, "smile" if t < 1.6 else ("laugh" if t < 4.2 or t > 8.2 else "oh" if t > 7.4 else "smile"))
    him.animate(t, "smile" if t < 2.6 else "laugh", 0.8)
    her.head(*keys([(0, 40, 0), (2.4, 50, 0), (3.4, 0, -8), (7.2, 0, -10), (8.6, 10, -16), (9.8, 6, -12), (10.5, 62, 0)], t))
    him.head(*keys([(0, 24, 0), (2.8, 40, 0), (3.6, 0, 0), (9.8, 0, 0), (10.6, 50, 0)], t))
    her.arm(
        1, *keys([(0, 20, 6), (1.4, 20, 6), (1.9, 160, 24), (3.6, 160, 24), (4.2, 20, 6), (7.4, 20, 6), (8.0, 120, 10), (9.8, 120, 10), (10.4, 160, 24)], t)
    )
    1.9 < t < 3.6 and her.arm(1, 160, 24 + 15 * math.sin(t * 9))
    P_ = [
        (k_[0], M + d * k_[1] + x * k_[2] + Vector((0, 0, k_[3])), M + d * k_[4] + x * k_[5] + Vector((0, 0, k_[6])), k_[7]) if len(k_) > 4 else tuple(k_)
        for k_ in S["cam"]
    ]
    return flight_(P_, t)


def flight_(K, t):
    if t <= K[0][0]:
        return K[0][1:]
    if t >= K[-1][0]:
        return K[-1][1:]
    n = next(i for i in range(len(K) - 1) if t <= K[i + 1][0])
    A, B = K[n], K[n + 1]
    h = B[0] - A[0]
    s = (t - A[0]) / h
    f = lambda k: np.array([*k[1], *k[2], k[3]], float)
    m = lambda i: 0 * f(K[i]) if i in (0, len(K) - 1) else (f(K[i + 1]) - f(K[i - 1])) / (K[i + 1][0] - K[i - 1][0])
    v = (2 * s**3 - 3 * s * s + 1) * f(A) + (s**3 - 2 * s * s + s) * h * m(n) + (-2 * s**3 + 3 * s * s) * f(B) + (s**3 - s * s) * h * m(n + 1)
    return Vector(v[:3]), Vector(v[3:6]), float(v[6])
