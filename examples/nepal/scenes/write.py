"""write.py: builds the 3D scenarios of the three versions (work/scenes/*.json)"""

import json, copy

E = "work/trials/"
J = lambda f: json.load(open(E + f + ".json"))
V = J("flightA4")
T = J("tem3")


def w(n, b, **k):
    d = copy.deepcopy(b)
    d.update(k)
    [d.pop(x) for x in [x for x, v in d.items() if v is None]]
    json.dump(d, open(f"work/scenes/{n}.json", "w"))


# ---- A
w("A_title", V, erase_letters=[158, 200])
w(
    "A_south",
    V,
    letters=None,
    mist=[170, [0.4, 0.47, 0.66]],
    low_mist=dict(V["low_mist"], density=0.12, veil=0),
    photos=[{"name": "L_DSCF8897", "keys": [[0, 0], [240, 0]]}],
    camera=[
        [0, -3.3, -23.2, 3.5, -5.4, -10, 3.0, 26],
        [80, -3.9, -21.0, 2.9, -5.7, -8, 3.6, 32],
        [160, -4.5, -18.8, 2.1, -5.9, -6.6, 4.5, 75],
        [215, -4.724, -17.774, 1.668, -5.943, -6.27, 4.837, 149.5],
        [240, -4.724, -17.774, 1.668, -5.943, -6.27, 4.837, 149.5],
    ],
    roll=[[0, 0], [140, 0], [215, 1.78], [240, 1.78]],
    thread=[[0, 0.1], [160, 0.42], [240, 0.5]],
    monotone=True,
)
w(
    "A_gorge",
    V,
    letters=None,
    camera=[
        [0, -5.2, -14.2, 3.5, -2.6, -9.0, 2.9, 25],
        [90, -3.0, -10.6, 3.6, 0.2, -6.0, 3.2, 25],
        [180, -0.4, -7.4, 3.9, 2.0, -3.0, 3.7, 25],
        [260, 1.5, -4.6, 4.25, 1.6, 0.0, 4.1, 25],
    ],
    thread=[[0, 0.40], [260, 0.86]],
    low_mist={"density": 1.5, "floor": [-26, 0.9, 1.2, 4.05], "thickness": 0.5, "veil": 0.012, "holes": [0.40, 0.56], "bounces": 4, "wind": 0.0015},
    sun=[118, 30, 4.6],
)
w(
    "A_end",
    V,
    letters=None,
    sun=[248, 13, 6.2],
    sun_colour=[1, 0.66, 0.40],
    camera=[
        [0, 1.9, -6.6, 5.4, -3.6, 4.2, 6.0, 30],
        [110, 2.6, -12.5, 6.6, -3.0, 2.0, 5.4, 28],
        [220, 1.6, -22.5, 8.8, -2.6, -2.0, 4.2, 27],
        [320, -0.6, -33, 11.5, -2.6, -6.0, 3.4, 27],
    ],
    thread=[[0, 1], [320, 1]],
    days=["J2", "J3", "J4", "J5", "J6", "J7", "J10", "J11"],
    width=0.02,
)
# ---- opening: the scale model rises, the camera pulls back to the start of the flyover and follows exactly its path (JOINT = frame 0 of the flyover)
import numpy as np


def curve(K, t):
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = (d[:-1] + d[1:]) / 2
    i = min(int(np.searchsorted(x, t)), len(x) - 1) - 1
    i = max(i, 0)
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


JOINT = 300
M = J("scaleB2")
continuation = [[JOINT + t, *[float(q) for q in curve(V["camera"], t)]] for t in range(0, 121, 10)]
w(
    "O_model",
    M,
    frame=[-17, 16, -32, 19],
    camera=[[0, -3.9, -15.8, 6.3, -0.9, -3, 2.6, 28], [90, -3.6, -16.4, 6.6, -1.6, -3.5, 3.1, 28], [200, -4.9, -22.5, 6.2, -3.2, -6.5, 4.0, 29]] + continuation,
    level=[[0, 2.9], [185, 8.2], [420, 8.2]],
    thread=[[0, 0], [420, 0]],
    towers=None,
    rock_bands=[(2.6, (0.42, 0.50, 0.30)), (3.5, (0.95, 0.55, 0.30)), (4.4, (0.95, 0.72, 0.55)), (5.2, (1.5, 1.5, 1.55)), (7.6, (1.9, 1.9, 2.0))],
    sun=[150, 20, 7.5],
    low_mist=dict(M["low_mist"], floor=[-26, 0.9, 1.6, 3.9]),
)
# ---- finale: back towards the rock face, twelve towers
w(
    "F_towers",
    V,
    letters=None,
    monotone=True,
    sun=[208, 22, 4.6],
    value=0.9,
    towers_colour=[0.8, 0.012, 0.006],
    thread=[[0, 1], [525, 1]],
    towers=[-1.22, 1.57, 4.13, 12, 200, 10],
    boldness=4.5,
    camera=[
        [0, -0.6, -27, 8.4, -2.4, 0, 4.6, 27],
        [90, 1.2, -14, 7.4, -2.2, 2.0, 5.2, 26],
        [180, 1.9, -3.7, 5.5, -1.6, 2.2, 5.5, 24],
        [330, 2.4, -5.0, 7.7, -1.8, 2.8, 6.1, 25],
        [525, 2.9, -7.4, 8.7, -1.9, 3.0, 6.0, 25],
    ],
)
# ---- C: the temple, to the rhythm of the photos
ph = list(T["photos"])
pt = lambda n: f"work/pt/{n}.jpg"


def put(i, L):
    for k, n in enumerate(L):
        p = pt(n)
        if p in ph:
            q = ph.index(p)
            ph[q], ph[i + k] = ph[i + k], p
        else:
            ph[i + k] = p


put(24, ["L_DSCF9137", "L_DSCF8712", "L_DSCF9051", "S_P1070344", "L_DSCF8893", "L_DSCF9160"])
put(54, ["L_DSCF9444", "L_DSCF9402", "S_P1070668", "L_DSCF9431", "L_DSCF9410", "L_DSCF9403"])
w(
    "C_wheel1",
    T,
    photos=ph,
    turn=0.011,
    door=[5000, 5100],
    mountain_from=9999,
    smoothing=14,
    camera=[[0, 2.4, 43.5, 27.2, -8.6, 50.6, 29.6, 22], [90, 2.3, 48.2, 28.8, -8.6, 50.0, 30.1, 25], [190, 1.9, 52.4, 30.2, -8.6, 49.8, 30.2, 27]],
)
w(
    "C_wheel2",
    T,
    photos=ph,
    turn=0.011,
    door=[5000, 5100],
    mountain_from=9999,
    smoothing=14,
    camera=[[0, -2.4, 104.5, 56.6, 8.6, 97.0, 54.6, 22], [90, -2.3, 99.5, 54.4, 8.6, 97.5, 53.9, 25], [190, -1.9, 95.4, 52.4, 8.6, 97.7, 53.8, 27]],
)
w("C_climb", T, photos=ph, door=[5000, 5100], mountain_from=9999, camera=[[0, 0.9, 55, 31.6, 0, 120, 68, 24], [200, 0.2, 88, 48.0, 0, 150, 84, 24]])
w(
    "C_flags",
    T,
    photos=ph,
    door=[5000, 5100],
    mountain_from=9999,
    smoothing=14,
    camera=[[0, -1.6, 104, 53.4, 1.5, 117, 70, 22], [150, 1.4, 110, 56.6, -1.0, 124, 72, 22]],
)
put(24, ["L_DSCF8712", "L_DSCF8752", "L_DSCF8720", "L_DSCF8760", "L_DSCF8767", "L_DSCF8731"])  # Kathmandu, first day
w(
    "C_town",
    T,
    photos=ph,
    turn=0.011,
    door=[5000, 5100],
    mountain_from=9999,
    smoothing=14,
    camera=[[0, 2.4, 43.5, 27.2, -8.6, 50.6, 29.6, 22], [90, 2.3, 48.2, 28.8, -8.6, 50.0, 30.1, 25], [190, 1.9, 52.4, 30.2, -8.6, 49.8, 30.2, 27]],
)
