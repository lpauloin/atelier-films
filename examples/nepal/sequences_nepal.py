"""prepares all the 3D image sequences of the film; sequences_nepal.py [name…]"""

import sys
import cv2, glob, numpy as np
from atelier.scenes.sequences import build, read_frames

N = set(sys.argv[1:])
v = lambda n: not N or n in N
LIFT = np.clip(((np.arange(256) / 255.0) ** 0.97) * 255, 0, 255).astype(np.uint8)
lift = lambda I: [cv2.LUT(a, LIFT) for a in I]  # valleys slightly brighter: the trail and the relief are readable


def gilded(
    V,
):  # the title in 3D gold (standing_title.py), laid down with its shadow; the bottom of the letters rises out of the mist; it dissolves when the camera reaches it
    o = list(V)
    for k in range(4, 101):
        M = cv2.imread(f"work/3d/W_title/i{k * 2:04d}.png", -1)
        if M is None:
            raise SystemExit(f"title: frame {k * 2} missing")
        a = V[k].astype(np.float32)
        h, w = a.shape[:2]
        M = M.astype(np.float32)
        A = M[..., 3] / 255
        if A.max() < 0.02:
            continue
        L_ = np.nonzero(A.max(1) > 0.5)[0]
        y0, y1 = L_[0], L_[-1]
        u = np.clip((k * 2 - 158) / 42, 0, 1)
        u = u * u * (3 - 2 * u)
        y = (np.arange(h) - y0) / max(1, y1 - y0)
        xs = np.arange(w) / w
        n = 0.5 + 0.5 * np.sin(xs * 17 + k * 0.03) * np.sin(xs * 7.3 - k * 0.02 + 1)
        mi = np.clip((y[:, None] - (0.74 + 0.16 * n[None])) / 0.34, 0, 1) * 0.62  # uneven mist at the foot of the letters
        T = (A * (1 - u) * (1 - mi))[..., None].astype(np.float32)
        s_ = cv2.GaussianBlur(np.roll(A, (int(h / 130), int(w / 260)), (0, 1)), (0, 0), w / 260)[..., None] * (1 - u)
        a = a * (1 - 0.42 * s_)
        c = M[..., :3]
        g = cv2.GaussianBlur(np.maximum(c - 190, 0) * A[..., None], (0, 0), w / 110) * (1 - u)
        o[k] = np.clip(a * (1 - T) + c * T + g * 0.55, 0, 255).astype(np.uint8)  # soft glow around the highlights
    return o


def opening():  # the scale model (0-420) becomes the real mountain: same camera, uneven front coming down from the summit
    M = lift(read_frames("work/3d/O_model"))
    V = gilded(lift(read_frames("work/3d/W_bare", 0, 206) + read_frames("work/3d/W_town", 206, 454)))
    J, a, b = 150, 154, 196
    h, w = M[0].shape[:2]  # frame 300 of the scale model = frame 0 of the flight
    r = np.random.default_rng(3)
    g = sum(cv2.resize(r.random((k * 9 // 16 + 2, k)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / k**0.6 for k in (6, 14, 40, 120))
    g = (g - g.min()) / (g.max() - g.min())
    f = np.linspace(0, 1, h, dtype=np.float32)[:, None] * 0.75 + g * 0.25
    o = M[:a]
    for i in range(a, b):
        u = (i - a + 1) / (b - a + 1) * 1.4 - 0.2
        m = np.clip((u - f) / 0.34 + 0.5, 0, 1)
        m = (m * m * (3 - 2 * m))[..., None]
        x = M[min(i, len(M) - 1)] * (1 - m) + V[i - J] * m
        o.append(np.clip(x, 0, 255).astype(np.uint8))
    return o + V[b - J :]


if "opening" in N:
    build("opening", opening())
if v("rock_wall"):
    build("rock_wall", read_frames("work/trials/f_takeoff2")[54:156])


def wait_for(f):  # a scene that is still rendering
    import os, time

    while not os.path.exists(f):
        time.sleep(5)
    time.sleep(3)


if "south" in N:  # the relief blends into the real photo, at the same framing (camera settled from frame 215 on)
    wait_for("work/3d/A_south2/i0240.jpg")
    A = read_frames("work/3d/A_south", 0, 150) + read_frames("work/3d/A_south2", 150, 242)
    Q = read_frames("work/3d/A_south")
    o = []
    for i, a in enumerate(A):
        u = np.clip((i * 2 - 207) / 22, 0, 1)
        u = u * u * (3 - 2 * u)
        x = a if u == 0 else cv2.addWeighted(a, 1 - u, Q[i], u, 0)
        h, w = x.shape[:2]
        z = 1.075
        o.append(cv2.warpAffine(x, np.float32([[z, 0, -0.022 * w], [0, z, -0.03 * h]]), (w, h), flags=cv2.INTER_CUBIC))
    build("south", o)
if "gorge" in N:
    wait_for("work/3d/A_gorge2/i0250.jpg")
for n, d, k in (
    ("gorge", "work/3d/A_gorge2", 15),
    ("end", "work/3d/A_end", 15),
    ("towers", "work/3d/F_towers", 15),
    ("arrival", "work/trials/f_tem3:0:280", 15),
    ("wheel1", "work/3d/C_wheel1", 13),
    ("town", "work/3d/C_town", 13),
    ("wheel2", "work/3d/C_wheel2", 13),
    ("climb", "work/3d/C_climb", 13),
    ("flags", "work/3d/C_flags", 13),
    ("door", "work/trials/f_tem3:410:720", 13),
):
    if v(n):
        q = d.split(":")
        I = read_frames(q[0], *[int(x) for x in q[1:]])
        if n in ("towers", "wheel2"):  # highlights held back: sky and snow keep their texture
            t = np.arange(256) / 255.0
            C = np.clip((t**1.22 * 0.90) * 255, 0, 255).astype(np.uint8)
            I = [cv2.LUT(a, C) for a in I]
        build(n, I, k)
# ---- the flights of the continuous journey (work/scenes/flights.py)
import os

FLIGHTS = ("departure", "chhomrong", "himalaya", "abc", "ghandruk", "pokhara", "town2")
if "V_town" in N:
    build("V_town", opening())
for n in FLIGHTS:
    if "V_" + n in N:
        build("V_" + n, lift(read_frames("work/3d/W_" + n + ("2" if n == "abc" else ""))))
if "V_landruk" in N:  # leaving the camp, then the approach to Annapurna South, which blends into the real photo
    A = read_frames("work/3d/W_landruk", 0, 222)
    Q = read_frames("work/3d/A_south", 80, 242)
    o = []
    for k, a in enumerate(A):
        i = k * 2 + 20
        u = np.clip((i - 207) / 22, 0, 1)
        u = u * u * (3 - 2 * u)
        x = a if u == 0 else cv2.addWeighted(a, 1 - u, Q[k - 30], u, 0)
        w_ = np.clip((i - 90) / 100, 0, 1)
        w_ = w_ * w_ * (3 - 2 * w_)
        h, w = x.shape[:2]
        z = 1 + 0.075 * w_
        o.append(cv2.warpAffine(x, np.float32([[z, 0, -0.022 * w * w_], [0, z, -0.03 * h * w_]]), (w, h), flags=cv2.INTER_CUBIC))
    build("V_landruk", lift(o))
if "V_end" in N:
    t = (np.arange(256) / 255.0) ** 1.12
    t = t - 0.050 * np.sin(2 * np.pi * t)
    C = np.clip(t * 0.98 * 255, 0, 255).astype(np.uint8)
    build("V_end", [cv2.LUT(a, C) for a in read_frames("work/3d/W_end")])


def finish(I):  # sharpness and local contrast: the 3D as sharp as the photos
    o = []
    for a in I:
        f = a.astype(np.float32)
        b = cv2.GaussianBlur(f, (0, 0), 1.1)
        g = cv2.GaussianBlur(f, (0, 0), 22)
        o.append(np.clip(f + 0.45 * np.clip(f - b, -22, 22) + 0.12 * (f - g), 0, 255).astype(np.uint8))
    return o


for n in (
    "V_bus1",
    "V_bus2",
    "V_chhomrongb",
    "V_himalayab",
    "V_abcb",
    "V_ghandrukb",
    "V_pokharab",
    "V_town2b",
    "R_town",
    "R_climb",
    "R_door",
    "R_wheel1",
    "R_wheel2",
):
    if n in N:
        build(n, finish(read_frames("work/3d/" + n)), 30 if os.path.exists(f"work/3d/{n}/i0001.jpg") else 15)
if "V_landrukb" in N:  # the end joins the real Annapurna South, at the framing of the next photo
    A = finish(read_frames("work/3d/V_landrukb"))
    o = []
    for k, a in enumerate(A):
        n = k * 2
        i = int(round((240 - (270 - n) * 0.8) / 2)) * 2
        w_ = np.clip((n - 203) / 42, 0, 1)
        w_ = w_ * w_ * (3 - 2 * w_)
        u = np.clip((n - 240) / 22, 0, 1)
        u = u * u * (3 - 2 * u)
        h, w = a.shape[:2]
        x = a
        if u > 0:
            q = cv2.resize(cv2.imread(f"work/3d/A_south/i{min(240, i):04d}.jpg"), (w, h), interpolation=cv2.INTER_CUBIC)
            x = cv2.addWeighted(a, 1 - u, q, u, 0)
        z = 1 + 0.075 * w_
        o.append(cv2.warpAffine(x, np.float32([[z, 0, -0.022 * w * w_], [0, z, -0.03 * h * w_]]), (w, h), flags=cv2.INTER_CUBIC))
    build("V_landrukb", o, 15)
if "trails" in N:  # the landscapes behind the photos: the map or the mountain, with the path and the "we are here" dot
    from atelier import project
    from atelier.terrain.flight import Flight, _scene

    os.makedirs("visuals/backdrops", exist_ok=True)
    for f, n, i in (
        ("bus1", "V_bus1", 150),
        ("camp", "V_landrukb", 60),
        ("landruk", "V_chhomrongb", 76),
        ("chhomrong", "V_himalayab", 60),
        ("himalaya", "V_abcb", 60),
        ("descent", "V_ghandrukb", 130),
        ("ghandruk", "V_pokharab", 70),
        ("lake", "V_pokharab", 156),
    ):
        if not os.path.exists(f"work/3d/{n}/i{i:04d}.jpg"):
            print("backdrop not ready", f)
            continue
        T = Flight(n)
        S = dict(T.scenario(), stages=[None, None])
        a = cv2.resize(cv2.imread(f"work/3d/{n}/i{i:04d}.jpg"), (1920, 1080), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f"visuals/backdrops/{f}.jpg", T.draw(a, i, 1920, 1080, S), [1, 95])
if "backdrops" in N:
    os.makedirs("visuals/backdrops", exist_ok=True)
    for n in FLIGHTS + ("landruk",):
        F = sorted(glob.glob(f"visuals/sequences/V_{n}/*.jpg"))
        cv2.imwrite(f"visuals/backdrops/{n}.jpg", cv2.imread(F[int(len(F) * (0.62 if n == "landruk" else 0.97))]))
    from atelier import project
    from atelier.core import photos

    for n, p in (("town", "L_DSCF8744"), ("wall", "L_DSCF9170"), ("lake", "L_DSCF9341"), ("temples", "L_DSCF9382")):
        cv2.imwrite(f"visuals/backdrops/{n}.jpg", photos.view(photos.photo(p, 2400), 1920, 1080))

if "exact" in N:  # frames rendered at the exact instants of the film (work/scenes/exact.py and .sh)
    import shutil
    from atelier.image.film_look import film_look

    for n in ("town2b", "bus2", "pokharab", "bus1"):
        M = [float(x) for x in open(f"work/scenes/E_{n}.txt")]
        d = f"visuals/exact/V_{n}"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        c = 0
        for j, x in enumerate(M):
            a = cv2.imread(f"work/3d/E_{n}/i{j:04d}.jpg")
            if a is not None:
                cv2.imwrite(f"{d}/{round(x * 100):05d}.jpg", film_look(finish([a])[0]), [1, 94])
                c += 1
        print("exact", n, c, "out of", len(M))
if "odd" in N:  # the interpolated frames of the fast transitions give way to the real ones
    from atelier.image.film_look import film_look

    for n in ("R_climb", "R_door"):
        for f in sorted(glob.glob(f"work/3d/odd/{n}/i*.jpg")):
            i = int(f[-8:-4])
            q = f"visuals/sequences/{n}/{i + 1:05d}.jpg"
            assert os.path.exists(q)
            cv2.imwrite(q, film_look(finish([cv2.imread(f)])[0]), [1, 94])
        print("odd", n, len(glob.glob(f"work/3d/odd/{n}/i*.jpg")))
