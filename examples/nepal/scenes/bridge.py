"""bridge.py: the bridge gag -> work/scenes/P_bridge.json (simulated deck: a heavy rope, taut, damped; each landing pushes it down)"""

import json, math, numpy as np

N, FPS = 204, 30
L0, L1 = -12.4, 13.4
NX = np.arange(L0, L1 + 0.01, 0.43)
M = len(NX)
dx = NX[1] - NX[0]
sag = lambda x: -1.55 * (1 - ((x - (L0 + L1) / 2) / ((L1 - L0) / 2)) ** 2)
ss = lambda u: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, u)))
IM = ["L_DSCF8849", "L_DSCF8975", "L_DSCF9251", "L_DSCF8919", "L_DSCF8847"]
X0 = [-8.7, -5.2, -1.7, 1.8, 5.3]
WIDTH, HEIGHT = 3.15, 3.15 * 9 / 16
TA = 1.10  # the print that leaves the screen is in the air, above the bridge; it falls
HA = 1.75
G = 2 * HA / 0.42**2  # falls by HA in 0.42 s
JUMPS = [(1.72, 0.45, 0.50), (2.42, 0.80, 0.62), (3.18, 1.25, 0.72), (4.02, 2.05, 0.98)]  # start, height, duration; higher and higher


def state(i, t):
    """-> advance, height above the deck, tilt, landed?"""
    x = X0[i]
    z = 0
    a = 0
    ground = True
    sg = 1 if i % 2 else -1
    if i == 0:
        if t < TA + 0.42:
            return x, HA - 0.5 * G * max(0, t - TA) ** 2, 0, False
    for k, (d, h, T) in enumerate(JUMPS):
        d = d + 0.085 * i if k < 3 else d
        u = (t - d) / T
        if u <= 0:
            break
        v = min(1, u)
        x += 0.92 * v
        if u < 1:
            z = 4 * h * u * (1 - u)
            a = sg * (5 + 3 * k) * math.sin(math.pi * u)
            ground = False
    return x, z, a, ground


SUB = 16
dt = 1 / FPS / SUB
u = np.zeros(M)
v = np.zeros(M)
c2 = 5.2**2
U = []
prev = [True] * 5
prev[0] = False
rng = np.random.default_rng(2)
for n in range(N + 1):
    U.append(u.copy())
    for k in range(SUB):
        t = n / FPS + k * dt
        f = np.zeros(M)
        for i in range(5):
            x, z, a, ground = state(i, t)
            w = np.exp(-0.5 * ((NX - x) / 0.75) ** 2)
            if ground:
                f -= w * 3.2  # weight resting on the deck
            if ground and not prev[i]:
                q = sum(1 for d, _, T in JUMPS if t > d + T - 0.05)
                v -= w * (1.35 + 0.55 * q)  # impact
            if not ground and prev[i]:
                v -= w * 0.55  # take-off push
            prev[i] = ground
        l = np.zeros(M)
        l[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        b = np.zeros(M)
        b[2:-2] = u[4:] - 4 * u[3:-1] + 6 * u[2:-2] - 4 * u[1:-3] + u[:-4]
        v += dt * (c2 * l * 0.62 - b * 6 - 1.15 * v + f - 3.0 * u)
        v[0] = v[-1] = 0
        u = u + dt * v
        u[0] = u[-1] = 0
U = np.array(U)
Z = sag(NX)[None] + U
cam = []
for n in range(N + 1):
    x = n / N
    p = np.array([-5.2 + 3.4 * ss(x * 1.1), -13.6 - 0.8 * ss(x), 2.5 - 0.25 * x])
    c = np.array([-1.7 + 3.6 * ss(x * 1.1), 0, 0.55])
    cam.append([*p, *c, 29.0])
yaw = lambda x, n: math.atan2(cam[n][0] - x, -cam[n][1])  # facing the camera
PRINTS = []
for n in range(N + 1):
    r = []
    for i in range(5):
        x, z, a, ground = state(i, n / FPS)
        d = float(np.interp(x, NX, Z[n]))
        slope = math.degrees(math.atan(np.interp(x + 0.6, NX, Z[n]) - np.interp(x - 0.6, NX, Z[n])) / 1.2) if ground else 0
        r.append([x, d + z + 0.05, a + slope * 0.8, 0.55 * yaw(x, n)])
    PRINTS.append(r)


def corners(q, n):
    """the four corners of the print on screen (fractions): top-left, top-right, bottom-right, bottom-left"""
    o = np.array(cam[n][:3])
    f = np.array(cam[n][3:6]) - o
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    up = np.cross(r, f)
    k = cam[n][6] / 36
    R = []
    a = -math.radians(q[2])
    w = q[3]
    ex = np.array([math.cos(w), math.sin(w), 0])
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        X, Z_ = sx * WIDTH / 2, sz * HEIGHT / 2
        X, Z_ = X * math.cos(a) - Z_ * math.sin(a), X * math.sin(a) + Z_ * math.cos(a)
        p = np.array([q[0], 0, q[1] + HEIGHT / 2]) + ex * X + np.array([0, 0, Z_]) - o
        d = p @ f
        R.append([0.5 + k * (p @ r) / d, 0.5 - k * (p @ up) / d * 16 / 9])
    return R


nA = int(TA * FPS)
nB = int((JUMPS[-1][0] + JUMPS[-1][2] / 2) * FPS)  # top of the last big jump
json.dump(
    {
        "N": N,
        "x": NX.tolist(),
        "z": Z.tolist(),
        "prints": PRINTS,
        "images": IM,
        "width": WIDTH,
        "height": HEIGHT,
        "camera": [[n, *map(float, c)] for n, c in enumerate(cam)],
        "entry": nA,
        "exit": nB,
        "cornersA": corners(PRINTS[nA][0], nA),
        "cornersB": corners(PRINTS[nB][4], nB),
        "sun": [62, 46, 4.2],
    },
    open("work/scenes/P_bridge.json", "w"),
)
print(N, nA, nB, "travel", U.min().round(2), U.max().round(2), np.round(corners(PRINTS[nB][4], nB), 2).tolist())
if __name__ == "__main__":
    import sys

    sys.path[:0] = ["."]
    import cv2, colours
    from atelier import project
    from atelier.themes.bare import View

    for i in IM:
        a = View(i).image(0.25, 3.0, 1280, 720)
        f = a.astype(np.float32) / 255
        g = f.mean(2, keepdims=True)
        a = (np.clip(g + (f - g) * 1.45, 0, 1) ** 1.42 * 255).astype(np.uint8)
        b = 13
        cv2.imwrite(f"work/scenes/tx_{i}.jpg", cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT, value=(236, 241, 244)), [1, 94])
