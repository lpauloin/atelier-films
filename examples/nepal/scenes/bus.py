"""bus.py: the two bus flights -> work/scenes/V_bus1.json, V_bus2.json"""

import json, copy, math, numpy as np
from atelier.terrain.trail import trace, road_ground as _road_ground, _h

REG = "route"
road_ground = lambda x, y: _road_ground(x, y, REG)
from atelier.terrain.flight import heading, F0
import flights

P, S, L = trace("route")
T = 0.26
import os

SMOOTHING = float(os.environ.get("SMOOTHING", 12))
LOOK_AHEAD = float(os.environ.get("LOOK_AHEAD", 4))
CAM = float(os.environ.get("CAM", 5))
AIM = float(os.environ.get("AIM", 0.45))  # length of the bus in km
g = np.exp(-0.5 * (np.arange(-60, 61) / SMOOTHING) ** 2)
g /= g.sum()
G = np.stack([np.convolve(np.pad(P[:, i], 60, mode="edge"), g, "valid") for i in range(3)], 1)  # smoothed driving line
at = lambda A, s: np.array([np.interp(s, S, A[:, i]) for i in range(3)])
e = lambda x: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(min(1.0, max(0.0, x)))


def photo(s, az, dz, l, title=None, alt=None, offset=0.0, where=None):
    q = at(G, s) if where is None else np.array([*where, 0.0])
    v = heading(az)
    q = q + np.array([-v[1], v[0], 0]) * offset
    d_ = P[:, :2] - q[:2]
    i_ = int(np.hypot(*d_.T).argmin())
    e_ = float(np.hypot(*d_[i_]))
    u_ = -d_[i_] / (e_ + 1e-6)
    q = q + np.r_[u_, 0] * max(0, 0.38 - e_)
    z = road_ground(q[0], q[1])
    return dict(c=[float(q[0]), float(q[1]), round(z + dz, 3)], az=az, l=l, title=title, alt=alt, foot=[float(q[0]), float(q[1]), z])


def full_frame_position(p):
    return np.array(p["c"]) + heading(p["az"]) * p["l"] * 26 / 36


def use_region(r):
    global P, S, L, G, REG
    REG = r
    P, S, L = trace(r)
    G = np.stack([np.convolve(np.pad(P[:, i], 60, mode="edge"), g, "valid") for i in range(3)], 1)


def flight(
    name,
    sa,
    sb,
    N,
    A,
    B,
    stages,
    start=None,
    far=2.1,
    height=0.95,
    stop=0.86,
    continuation=None,
    show_at=0,
    part=0.04,
    bus=True,
    colour=None,
    reg="route",
    soft=None,
    flyover=0.0,
    **k,
):
    G, look_ahead, cam_ = (
        globals()["G"],
        LOOK_AHEAD,
        CAM,
    )  # soft=(smoothing of the line, look-ahead/look-behind in km, smoothing of the camera): readable bends when the bus crosses the country; flyover: passes above the starting photo instead of going through it
    if soft:
        g_ = np.exp(-0.5 * (np.arange(-240, 241) / soft[0]) ** 2)
        g_ /= g_.sum()
        G = np.stack([np.convolve(np.pad(P[:, i], 240, mode="edge"), g_, "valid") for i in range(3)], 1)
        look_ahead, cam_ = soft[1:]
    K = []
    pos = []
    bus_heading = None
    mv = lambda x: sa + (sb - sa) * (lambda u: u * u * (3 - 2 * u) if u < 1 else 1.0)(min(1.0, max(0.0, (x - part) / (stop - part))))
    for n in range(N + 1):
        x = n / N
        s = mv(x)
        w = at(G, s)
        w2 = at(G, min(S[-1], s + look_ahead))
        w0 = at(G, max(0, s - look_ahead))
        t = (w2 - w0)[:2]
        t /= np.linalg.norm(t)
        b = at(P, s)
        b2 = at(P, min(S[-1], s + 0.7))
        b0 = at(P, max(0, s - 0.7))
        h = b2 - b0
        a = math.atan2(h[1], h[0])
        bus_heading = a if bus_heading is None else bus_heading + 0.28 * ((a - bus_heading + math.pi) % (2 * math.pi) - math.pi)
        c_, s_ = math.cos(bus_heading), math.sin(bus_heading)
        hh = sorted(road_ground(b[0] + T * u * c_ - T * v * s_, b[1] + T * u * s_ + T * v * c_) for u in (-0.3, 0, 0.3) for v in (-0.12, 0.12))
        z = hh[3] * 0.6 + hh[4] * 0.4
        zz = z if n == 0 else pos[-1][2] + 0.25 * (z - pos[-1][2])
        z = max(zz, z - 0.06)
        speed = (mv(min(1, x + 1 / N)) - mv(max(0, x - 1 / N))) / 2
        jolt = 0.5 * min(1, speed / 0.25)
        pos.append(
            [
                float(b[0]),
                float(b[1]),
                float(z + 0.007 + 0.007 * jolt * abs(math.sin(n * 0.75))),
                bus_heading,
                0.045 * jolt * math.sin(n * 0.75 + 0.6),
                0.05 * jolt * math.sin(n * 0.41),
                float(s / (T * 0.062)),
            ]
        )
        l = np.array([t[1], -t[0]])
        side = 0.7 * math.sin(x * math.pi * 1.4 + 0.4)
        p = np.r_[w[:2] - t * far + l * side, w[2] + height]
        p[2] = max(p[2], max(road_ground(*(p[:2] + (w[:2] - p[:2]) * u)) for u in (0, 0.12, 0.25, 0.4)) + 0.50)
        c = np.r_[w[:2] + t * 1.7, w[2] + 0.15] * (1 - AIM) + np.r_[b[:2], z + 0.05] * AIM
        f = F0
        if start is not None:
            y = 1 - e((x - 0.03) / 0.27)
            p = p * (1 - y) + np.array(start[0]) * y
            c = c * (1 - y) + np.array(start[1]) * y
        if A:
            y = 1 - e(x / 0.36)
            q0 = full_frame_position(A) + heading(A["az"]) * 3.0 * A["l"] * e(x / 0.20) + np.array([0, 0, 0.5]) * e(x / 0.2)
            p = p * (1 - y) + q0 * y
            c = c * (1 - y) + np.array(A["c"]) * y
        if B:
            y = e((x - 0.68) / 0.26)
            q0 = full_frame_position(B) + heading(B["az"]) * 3.2 * B["l"] * (1 - e((x - 0.80) / 0.20)) + np.array([0, 0, 0.4]) * (1 - e((x - 0.8) / 0.2))
            p = p * (1 - y) + q0 * y
            c = c * (1 - y) + np.array(B["c"]) * y
        if flyover:
            p[2] += flyover * math.exp(-(((x - 0.15) / 0.055) ** 2))
        K.append([n, *map(float, p), *map(float, c), f])
    r = np.array(K)
    q = r.copy()
    gg = np.exp(-0.5 * (np.arange(-24, 25) / cam_) ** 2)
    gg /= gg.sum()
    for i in range(1, 8):
        pa = np.r_[2 * r[0, i] - r[24:0:-1, i], r[:, i], 2 * r[-1, i] - r[-2:-26:-1, i]]
        q[:, i] = np.convolve(pa, gg, "valid")
    d = copy.deepcopy(flights.V)
    d.update(
        camera=[[int(a[0]), *map(float, a[1:])] for a in q],
        monotone=True,
        clearance=0.02,
        stages=[A, B],
        data=reg,
        roadway=True,
        water=True,
        near=11.0,
        mesh=1,
        bus={"size": T, "pos": pos},
        trail={"reg": reg, "s": [float(mv(n / N)) for n in range(N + 1)], "stages": stages, "hole": [0.20, 0.30], "continuation": continuation},
        show_at=show_at,
    )
    flights.style(d)
    d.pop("thread", None)
    d["fold_back"] = True
    i0 = int(0.36 * N)
    xy = pos[i0 + int(0.05 * N)][:2]
    d["topo"] = {
        "wave": [[0, *xy, -2.0], [i0, *xy, -1.5], [i0 + int(0.10 * N), *xy, 5.0], [int(0.62 * N), *xy, 40.0], [N, *xy, 120.0]],
        "bright": 0.80,
        "ring": 0.9,
        "real": [3.2, 4.2],
    }
    d["shutter"] = 0.05
    d["low_mist"]["strength"] = [[0, 0.0], [i0 + int(0.04 * N), 0.0], [int(0.62 * N), 1.0]]
    d.pop("topo")
    d["low_mist"]["strength"] = [[0, 0.55], [N, 0.8]]
    d["value"] = 1.12
    d["saturation"] = 1.02
    d["altitude_bands"] = dict(d["altitude_bands"], strength=0.0, snow_strength=0.0)  # real landscape from start to finish: the map only gives the route
    d["mist"] = [190, d["mist"][1]]
    d["low_mist"] = dict(d["low_mist"], floor=[-200, 0.75, 0.0, 1.35], thickness=0.20, density=0.55)
    d.update(k)
    d["trail"]["outbound"] = reg == "route2"
    if colour:
        d["bus"]["colours"] = colour
    if not bus:
        d.pop("bus")
        d["trail"].update(hole=None, outbound=True)
        d["shutter"] = 0.2
    json.dump(d, open(f"work/scenes/V_{name}.json", "w"))
    print(name, N, "min ground", min(a[3] - road_ground(a[1], a[2]) for a in q))


if __name__ == "__main__":
    M = photo(L["Mugling"][0] - 3, 95, 1.15, 1.1)
    K = photo(230.6, 178, 1.2, 1.1, "AUSTRALIAN CAMP", "2 055 m", where=(-4.27, -25.17))
    a = at(G, 0)
    d0 = (a[0] + 6.2, a[1] - 7.2, a[2] + 3.6), (a[0] - 14, a[1] + 13.4, a[2] - 0.9)
    MORNING = [112, 27, 6.6]
    EVENING = [232, 27, 6.4]
    flight("bus1", 0.3, L["Mugling"][0] - 9, 300, None, M, ["Katmandou", "Galchhi", "Malekhu", "Mugling"], start=d0, show_at=190, part=0.10, sun=MORNING)
    flight(
        "bus2",
        L["Mugling"][0] + 2,
        L["Kande"][0] - 0.5,
        300,
        M,
        K,
        ["Mugling", "Dumre", "Damauli", "Pokhara", "Kande"],
        continuation=190,
        show_at=205,
        stop=0.80,
        sun=MORNING,
        far=3.6,
        height=2.3,
        soft=(45, 10, 9),
    )
    use_region("route2")
    Bi = photo(L["Birethanti"][0] + 1.5, 290, 1.1, 1.0)
    Po = photo(L["Pokhara"][0], 318, 1.0, 1.2, "POKHARA")
    Ka = photo(L["Katmandou"][0] - 1, 250, 1.2, 1.5, "KATMANDOU")
    RB = {"bottom": [0.60, 0.03, 0.025], "band": [0.03, 0.26, 0.12]}  # the real bus of the return trip: white and red
    flight(
        "pokharab",
        L["Birethanti"][0] + 3,
        L["Pokhara"][0],
        240,
        Bi,
        Po,
        ["Birethanti"],
        reg="route2",
        colour=RB,
        show_at=135,
        far=2.1,
        height=0.95,
        stop=0.84,
        signboard=150,
        sun=EVENING,
    )
    flight(
        "town2b",
        L["Pokhara"][0] + 1,
        L["Katmandou"][0] - 1,
        255,
        Po,
        Ka,
        ["Damauli", "Mugling", "Malekhu"],
        reg="route2",
        colour=RB,
        show_at=140,
        far=3.6,
        height=2.3,
        soft=(45, 10, 9),
        flyover=1.1,
        stop=0.86,
        signboard=155,
        sun=EVENING,
    )
