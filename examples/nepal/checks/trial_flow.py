import sys

sys.path.insert(0, "work/t")
import shots, cv2, numpy as np
from atelier.terrain import flight
from atelier.themes import bare

O = [p for p in shots.L if type(p.view).__name__ in ("Scroll", "Flight") and p.view.name not in ("V_town2b", "V_bus1", "V_bus2")]
R = []
for p in O:
    v = p.view
    X = []
    g = flight.Flight.background

    def f(s, x, W, H):
        X.append(x)
        raise StopIteration

    flight.Flight.background = f
    T = np.arange(int(np.ceil(p.t0 * 30)), int(p.t1 * 30))
    for i in T:
        try:
            v.image(i / 30 - p.t0 + 0.25, p.t1 - p.t0 + 0.5, 64, 36)
        except StopIteration:
            pass
    flight.Flight.background = g
    X = np.array(X) * 30
    fr = X % 1
    F = bare._sequence(v.name)
    m = []
    sm = lambda k: cv2.resize(cv2.imread(F[min(len(F) - 1, k)], cv2.IMREAD_REDUCED_COLOR_4), (160, 90)).astype(int)
    c = [j for j in range(len(X)) if 0.25 < fr[j] < 0.75][::6]
    m = [(np.abs(sm(int(X[j])) - sm(int(X[j]) + 1)).mean(), j) for j in c]
    m = sorted(m)[::-1]
    ch = []
    [ch.append(j) for _, j in m if all(abs(j - q) > 12 for q in ch)]
    print(v.name, "fractions", len(c) * 6, "/", len(X), "worst", round(m[0][0], 1) if m else 0)
    if ch:
        l = [cv2.resize(v.background(X[j] / 30, 1920, 1080), (800, 450)) for j in ch[:3]]
        l += [l[0] * 0] * (3 - len(l))
        cv2.putText(l[0], v.name, (10, 30), 0, 1, (0, 255, 255), 2)
        R.append(np.hstack(l))
for k in range(0, len(R), 5):
    cv2.imwrite(f"work/t/review/e{k // 5}.jpg", np.vstack(R[k : k + 5]))
