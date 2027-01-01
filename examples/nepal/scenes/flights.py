"""flights.py: the stages (photos standing in the relief) and the flights between them -> work/scenes/V_*.json"""

import json, copy
from atelier import project
from atelier.terrain.flight import *

J = lambda n: json.load(open(f"work/scenes/{n}.json"))
V = J("A_south")
SOUTH = V["camera"]
[V.pop(k, None) for k in ("photos", "camera", "roll", "thread", "letters", "erase_letters", "monotone")]
MIST = dict(low_mist=J("A_gorge")["low_mist"], sun=J("A_gorge")["sun"], mist=J("A_gorge")["mist"])


def e(x, y, dz, az, l, title=None, alt=None):
    return dict(c=[x, y, round(ground(x, y) + dz, 3)], az=az, l=l, title=title, alt=alt, foot=[x, y, ground(x, y)])


E = dict(
    town=e(0.35, -5.6, 1.75, 197, 1.0, "KATMANDOU"),
    south=e(-5.0, -28.6, 0.95, 184, 1.0),
    camp=e(-4.27, -25.0, 0.62, 186, 1.0, "AUSTRALIAN CAMP", "2 055 m"),
    landruk=e(-4.68, -17.9, 0.95, 184, 1.0),
    chhomrong=e(-5.3, -12.6, 0.80, 182, 1.0, "CHHOMRONG", "2 197 m"),
    himalaya=e(1.1, -5.05, 0.95, 212, 0.9, "HIMALAYA", "2 842 m"),
    abc=e(0.18, -0.05, 0.75, 175, 0.9, "CAMP DE BASE", "4 130 m"),
    ghandruk=e(-6.47, -17.19, 0.72, 176, 1.0, "GHANDRUK", "2 022 m"),
    pokhara=e(-7.2, -25.4, 1.25, 180, 1.0, "POKHARA"),
    town2=e(-4.6, -28.4, 1.15, 182, 1.0, "KATMANDOU"),
)
ALTITUDE_BANDS = {
    "strength": 0.42,
    "snow_strength": 0.35,
    "snow": [4.5, 5.5],
    "slope": [0.56, 0.80],
    "c_snow": [0.74, 0.78, 0.85],
    "c_red": [0.26, 0.085, 0.042],
    "c_red2": [0.22, 0.130, 0.075],
    "disorder": 1.8,
}


def style(
    d,
):  # the same mountain everywhere: satellite colors strengthened by altitude band (green, rust, snow), same contrast, same light mist in the distance
    b = d["low_mist"]
    d["low_mist"] = (
        dict(b, density=1.05, glow=0.12, veil=0.004)
        if b["density"] > 1
        else dict(b, density=1.0, thickness=0.24, floor=[-26, 0.85, 1.6, 3.75], holes=[0.42, 0.60], veil=0.0012, glow=0.22)
    )
    d.update(
        altitude_bands=ALTITUDE_BANDS,
        look="AgX - High Contrast",
        value=min(d["value"], 1.0),
        over=0.05,
        letters_colour=[1, 0.62, 0.07],
        glow_letters=0.6,
        glow_colour=[1, 0.50, 0.01],
    )
    return d


def write(n, K, stages, thread, base=V, start=None, **k):
    d = copy.deepcopy(base)
    d.update(camera=[[round(q[0]), *map(float, q[1:])] for q in K], monotone=True, clearance=0.02, thread=thread, stages=stages)
    d.update(k)
    style(d)
    d.update(over=k.get("over", 0.05))
    d["low_mist"].update(k.get("extra", {}))
    d.pop("extra", None)
    json.dump(d, open(f"work/scenes/V_{n}.json", "w"))
    N = K[-1][0]
    b = stages[1]
    a = max(K[0][0], 0)
    print(
        f"{n:10s} frames {K[0][0]}-{N} hidden:",
        hidden_frames(b, K, int(a + (N - a) * 0.45), N) if b else "-",
        "min ground",
        round(min(curve(K, t)[2] - ground(*curve(K, t)[:2]) for t in range(int(a), int(N))), 2),
    )


def flight(n, a, b, N, thread, base=V, k=None, **o):
    write(n, flight_keys(E[a], E[b], N, **(k or {})), [E[a], E[b]], [[0, thread[0]], [N, thread[1]]], base, **o)


def approach(b, n0, n1):
    c = np.array(E[b]["c"])
    q = c + heading(E[b]["az"]) * 3.4 * E[b]["l"] + np.array([0, 0, 0.45])
    return [[n0, *q, *c, F0], [n1, *full_frame_position(E[b]), *c, F0]]


def leave(a, n1):
    c = np.array(E[a]["c"])
    q = full_frame_position(E[a]) + heading(E[a]["az"]) * 1.7 * E[a]["l"] + np.array([0, 0, 0.35])
    return [[0, *full_frame_position(E[a]), *c, F0], [n1, *q, *c, F0]]


if __name__ == "__main__":
    A = J("A_title")
    write(
        "town",
        [k for k in A["camera"] if k[0] <= 340] + approach("town", 405, 453),
        [None, E["town"]],
        [[0, 0.02], [80, 0.3], [170, 0.55], [330, 0.8], [453, 0.9]],
        {k: v for k, v in A.items() if k not in ("camera", "thread")},
        frame_range=[-300, 453],
        signboard=300,
        show_at=215,
        monotone=False,
    )
    W = json.load(open("work/trials/takeoff2.json"))["camera"][0]
    write(
        "departure",
        [[0, *W[1:]], [16, *W[1:]], [45, 0.75, -2.4, 5.6, -3.4, 4.6, 5.4, 34], [95, 0.6, -9.5, 7.6, -2.8, 3, 5.0, 30], [165, -3.0, -21, 6.3, -3.4, -7, 3.6, 27]]
        + approach("camp", 214, 259),
        [None, E["camp"]],
        [[0, 1], [150, 0.0], [259, 0.045]],
        signboard=175,
    )
    S = [[k[0] - 20, *k[1:]] for k in SOUTH if k[0] >= 80]
    write(
        "landruk",
        leave("camp", 26) + S,
        [E["camp"], None],
        [[0, 0.05], [140, 0.42], [220, 0.5]],
        roll=[[0, 0], [120, 0], [195, 1.78], [220, 1.78]],
        mist=J("A_south")["mist"],
        over=0.02,
        extra={"strength": [[70, 1.0], [150, 0.06]]},
    )
    flight("chhomrong", "landruk", "chhomrong", 150, (0.30, 0.42))
    flight("himalaya", "chhomrong", "himalaya", 164, (0.45, 0.80), {**V, **MIST}, dict(height=0.6))
    flight("abc", "himalaya", "abc", 164, (0.80, 1.0), {**V, **MIST}, dict(height=1.6))
    d = J("V_abc")
    d["camera"] = [*d["camera"][:3], [122, 0.45, -3.3, 5.95, 0.18, -0.05, 4.86, 26.0], [146, 0.30, -1.45, 5.42, 0.18, -0.05, 4.86, 26.0], d["camera"][-1]]
    json.dump(d, open("work/scenes/V_abc.json", "w"))
    print(
        "abc clearance", [round(float(curve(d["camera"], t)[2] - ground(*curve(d["camera"], t)[:2])), 2) for t in range(104, 165, 8)]
    )  # we pass above the ridge
    write(
        "ghandruk",
        leave("abc", 30)
        + [[62, 0.8, -4.2, 6.6, -2.6, 3, 5.2, 28], [100, 0.6, -11, 7.8, -3.4, 1, 5.0, 28], [150, -3.0, -24.5, 6.4, -5.6, -13, 3.2, 27]]
        + approach("ghandruk", 186, 223),
        [E["abc"], E["ghandruk"]],
        [[0, 1], [223, 1]],
        days=["J2", "J3", "J4", "J5", "J6", "J7", "J10", "J11"],
        signboard=140,
    )
    J8 = [
        "J2",
        "J3",
        "J4",
        "J5",
        "J6",
        "J7",
        "J10",
        "J11",
    ]  # heading south: the camera pulls back while keeping the mountain on the horizon, the next photo enters from the bottom
    write(
        "pokhara",
        leave("ghandruk", 28) + [[72, -7.0, -25.6, 4.9, -5.6, -9, 3.0, 26]] + approach("pokhara", 116, 154),
        [E["ghandruk"], E["pokhara"]],
        [[0, 1], [154, 1]],
        days=J8,
        signboard=84,
    )
    write(
        "town2",
        leave("pokhara", 28) + [[66, -5.6, -31.6, 4.7, -4.6, -14, 3.2, 26]] + approach("town2", 106, 145),
        [E["pokhara"], E["town2"]],
        [[0, 1], [145, 1]],
        days=J8,
        signboard=60,
    )
    F = J("F_towers")
    write(
        "end",
        leave("town2", 28) + [[70, -2.6, -25.5, 7.6, -2.4, 0, 4.8, 27]] + [[k[0] + 42, *k[1:]] for k in F["camera"] if k[0] >= 90],
        [E["town2"], None],
        [[0, 1], [567, 1]],
        {**{k: v for k, v in F.items() if k not in ("camera", "thread")}, "towers": [*F["towers"][:4], F["towers"][4] + 42, F["towers"][5]]},
    )
