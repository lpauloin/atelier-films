"""place_bus.py: the bus exactly on the roadway (axis and height); writes B_<scene>.json (corrected scenario + list of the frames to redo)"""

import json
import numpy as np
from atelier import paths
from atelier.terrain.trail import trace, road_ground

T = 0.26
tot = 0
D = {"route": paths.DATA + "/route/wide.json", "route2": paths.DATA + "/route2/wide.json"}
for sc in ("bus1", "bus2", "pokharab", "town2b"):
    V = json.load(open(f"work/scenes/V_{sc}.json"))
    reg = V["data"]
    P, S, _ = trace(reg)
    G = json.load(open(D[reg]))
    Q = np.array(G["pts"])
    print(sc, "max gap between bus axis and roadway", round(float(max(np.hypot(*(Q[:, :2] - p[:2]).T).min() for p in V["bus"]["pos"])), 3))
    s_ = np.array(V["trail"]["s"], float)
    for pre in "EV":
        M = np.array([float(x) for x in open(f"work/scenes/E_{sc}.txt")]) if pre == "E" else np.arange(len(s_)).astype(float)
        J = json.load(open(f"work/scenes/{pre}_{sc}.json"))
        old = np.array(J["bus"]["pos"], float)
        new = old.copy()
        for j, n in enumerate(M):
            s = np.interp(n, np.arange(len(s_)), s_)
            b = [np.interp(s, S, P[:, i]) for i in (0, 1)]
            c, q = np.cos(old[j, 3]), np.sin(old[j, 3])
            r = G["pts"]
            k = int(np.hypot(*(Q[:, :2] - b).T).argmin())
            hh = sorted(road_ground(b[0] + T * u * c - T * v * q, b[1] + T * u * q + T * v * c, reg) for u in (-0.3, 0, 0.3) for v in (-0.12, 0.12))
            z = max(Q[k, 2] + 0.007, hh[3] * 0.6 + hh[4] * 0.4)
            new[j, :3] = b[0], b[1], z + 0.007
        d = np.linalg.norm(new[:, :3] - old[:, :3], axis=1)
        dz = old[:, 2] - new[:, 2]
        ex = set(int(x) for x in M) if 0 else None
        bad = np.nonzero(d > 0.03)[0]
        if pre == "V":
            m = [float(x) for x in open(f"work/scenes/E_{sc}.txt")]
            bad = np.array([j for j in bad if not m[0] + 1 < j < m[-1] - 1], int)  # the rest is already replaced by the exact frames
        J["bus"]["pos"] = new.tolist()
        J["images"] = [int(x) for x in bad]
        json.dump(J, open(f"work/scenes/B{pre}_{sc}.json", "w"))
        tot += len(bad)
        print(" ", pre, len(M), "max gap", d.max().round(3), "max above", dz.max().round(3), "below", dz.min().round(3), "to redo", len(bad), bad.tolist())
print("total", tot)
