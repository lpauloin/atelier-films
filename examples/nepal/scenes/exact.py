"""exact.py: the exact instants at which the film looks at the fast flights, between two rendered frames -> scenario E_<scene> (one frame per film frame) and table work/scenes/E_<scene>.txt"""

import sys, json

sys.path.insert(0, "work/t")
import shots, numpy as np
from atelier.terrain import flight

L = shots.L
C = {"V_town2b": 0.85, "V_bus2": 1.05, "V_bus1": 1.05, "V_pokharab": 1.05}
R = []


def background(s, x, W, H):
    R.append(x * 30)
    raise StopIteration


flight.Flight.background = background
for name, threshold in C.items():
    p = [p for p in L if getattr(p.view, "name", 0) == name][0]
    R.clear()
    N = []
    for i in range(int(np.ceil(p.t0 * 30)), int(p.t1 * 30)):
        R.clear()
        try:
            p.view.image(i / 30 - p.t0 + 0.25, p.t1 - p.t0 + 0.5, 1920, 1080)
        except StopIteration:
            N.append(R[0])
    N = np.array(N)
    d = np.gradient(N)
    J = np.nonzero(d > threshold)[0]
    a, b = J[0], J[-1] + 1
    M = N[a:b]
    S = json.load(open(f"work/scenes/{name}.json"))
    K = np.array(S["camera"], float)
    B = np.array(S["bus"]["pos"], float)
    B[:, 3] = np.unwrap(B[:, 3])
    f = lambda T, n: np.array([np.interp(n, np.arange(len(T)), T[:, c]) for c in range(T.shape[1])]).T
    cam = np.array([flight.curve(S["camera"], n, S.get("monotone")) for n in M])
    S["camera"] = [[j, *map(float, q)] for j, q in enumerate(cam)]
    S["bus"]["pos"] = [list(map(float, q)) for q in f(B, M)]
    g = S["low_mist"]["strength"]
    S["low_mist"]["strength"] = [[j, float(np.ravel(flight.curve(g, n))[0])] for j, n in enumerate(M)]
    S["stages"] = [None, None]
    json.dump(S, open(f"work/scenes/E{name[1:]}.json", "w"))
    open(f"work/scenes/E{name[1:]}.txt", "w").write("\n".join(f"{n:.4f}" for n in M))
    print(name, "film frames", len(N), "fast", a, "to", b, "=", len(M), "n", M[0].round(1), M[-1].round(1), "max step", d.max().round(2))
