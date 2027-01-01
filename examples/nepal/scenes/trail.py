"""trail.py: the flights along the trail, camera following the path -> work/scenes/V_*b.json"""

import json, copy, numpy as np
from flights import E, V, MIST, J, style, leave, approach, curve, F0
from atelier.terrain.trail import follow, walker_position, trace
from atelier.terrain.flight import ground

L_OUT, L_BACK = trace()[2], trace(True)[2]
ss = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, x)))


def write(n, K, stages, reg, sa, sb, names, base=V, x0=0.0, x1=1.0, **k):
    N = K[-1][0]
    d = copy.deepcopy(base)
    [d.pop(q, None) for q in ("thread",)]
    d.update(camera=[[int(q[0]), *map(float, q[1:])] for q in K], monotone=True, clearance=0.02, stages=stages)
    c = k.pop("trail_more", {})
    mm = k.pop("mist_more", {})
    d.update(k)
    style(d)
    d["low_mist"].update(mm)
    d["altitude_bands"] = dict(d["altitude_bands"], strength=0.16)
    d["value"] = 1.05
    d["saturation"] = 1.0
    d["sat"] = "sat_light.jpg"
    d["sun"] = [128, 44, 4.4]
    d["fold_back"] = True
    d["shutter"] = 0.22
    d["low_mist"]["strength"] = d["low_mist"].get("strength") or [[0, 0.6], [N, 1.0]]
    if False:  # the map first, then the wave starts from the walker and the mountain becomes real
        t0, t1 = 0.34 * N, 0.62 * N
        P, S_, _ = trace()
        m = walker_position((0.40 - x0) / (x1 - x0), sa, sb)
        w = [float(np.interp(m, S_, P[:, i])) for i in (0, 1)]
        d["topo"] = {"wave": [[0, *w, -1.5], [int(t0), *w, -1.2], [int(t0 + 0.12 * N), *w, 2.2], [int(t1), *w, 14.0], [N, *w, 30.0]], "bright": 0.78}
        d["low_mist"]["strength"] = [[0, 0.0], [int(t0 + 0.05 * N), 0.0], [int(t1), 1.0]] + (
            [[int(0.72 * N), 1.0], [int(0.82 * N), 0.06]] if n == "landruk" else []
        )
    if n in ("himalaya", "abc"):
        d["low_mist"]["strength"] = [[0, 0.30], [120, 0.35], [255, 0.55]] if n == "himalaya" else [[0, 0.45], [255, 0.7]]
    d["low_mist"].update(density=min(d["low_mist"]["density"], 0.62))
    d["trail"] = dict(reg=reg, s=[float(walker_position(min(1, max(0, (i / N - x0) / (x1 - x0))), sa, sb)) for i in range(N + 1)], stages=names, **c)
    json.dump(d, open(f"work/scenes/V_{n}b.json", "w"))
    print(n, N, "clearance", round(min(curve(K, i)[2] - ground(*curve(K, i)[:2]) for i in range(0, N, 4)), 2))


def smoothed(K, r=5):
    a = np.array(K, float)
    N = int(a[-1, 0])
    D = np.array([curve(K, i) for i in range(N + 1)])
    g = np.exp(-0.5 * (np.arange(-3 * r, 3 * r + 1) / r) ** 2)
    g /= g.sum()
    q = D.copy()
    for i in range(7):
        q[:, i] = np.convolve(np.r_[2 * D[0, i] - D[3 * r : 0 : -1, i], D[:, i], 2 * D[-1, i] - D[-2 : -3 * r - 2 : -1, i]], g, "valid")
    return [[i, *v] for i, v in enumerate(q)]


THIN = {"density": 0.55, "glow": 0.16, "veil": 0.0025}
if __name__ == "__main__":
    N = 270
    K = follow(E["camp"], None, L_OUT["Australian Camp"][0], L_OUT["Landruk"][0], N, i0=0.17)
    A = [[k[0], *k[1:]] for k in J("V_landruk")["camera"]]
    R = []
    for q in K:
        y = ss((q[0] / N - 0.56) / 0.34)
        f = np.array(curve(A, 220 - (N - q[0]) * 0.8))
        R.append([q[0], *(np.array(q[1:]) * (1 - y) + f * y)])
    write(
        "landruk",
        smoothed(R),
        [E["camp"], None],
        False,
        L_OUT["Australian Camp"][0],
        L_OUT["Landruk"][0],
        ["Pothana", "Tolka", "Landruk"],
        x1=0.86,
        roll=[[0, 0], [200, 0], [250, 1.78], [270, 1.78]],
        mist=J("A_south")["mist"],
        trail_more={},
        mist_more={"strength": [[110, 1.0], [215, 0.06]]},
    )
    for a, b, la, lb, n in (
        ("landruk", "chhomrong", "Landruk", "Chhomrong", ["New Bridge", "Jhinu"]),
        ("chhomrong", "himalaya", "Chhomrong", "Himalaya", ["Sinuwa", "Bamboo", "Dovan"]),
        ("himalaya", "abc", "Himalaya", "Annapurna Base Camp", ["Deurali"]),
    ):
        write(
            b,
            smoothed(follow(E[a], E[b], L_OUT[la][0], L_OUT[lb][0], 255)),
            [E[a], E[b]],
            False,
            L_OUT[la][0],
            L_OUT[lb][0],
            n,
            {**V, **MIST} if b != "chhomrong" else V,
            mist_more=THIN if b != "chhomrong" else {},
        )
    K = (
        leave("abc", 34)
        + [[78, 1.5, -6.2, 6.4, 0.7, -1.6, 3.7, 27], [128, -0.2, -13.6, 7.4, -1.3, -4.6, 2.9, 27], [186, -3.4, -25.0, 6.2, -5.2, -13, 2.4, 27]]
        + approach("ghandruk", 222, 262)
    )
    write(
        "ghandruk",
        smoothed(K, 7),
        [E["abc"], E["ghandruk"]],
        True,
        0,
        L_BACK["Ghandruk"][0],
        ["Annapurna Base Camp", "Deurali", "Himalaya", "Bamboo", "Chhomrong"],
        x0=0.06,
        x1=0.86,
        signboard=175,
        trail_more={"outbound": True},
    )
    # pokhara and town2: the real road, see bus.py
