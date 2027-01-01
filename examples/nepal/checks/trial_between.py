import sys, time

sys.path.insert(0, "work/t")
import shots, cv2, numpy as np
from atelier.terrain import flight
from atelier.themes import bare

sharpness = lambda a: cv2.Laplacian(cv2.cvtColor(a[540:], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
R = []
for name, t0 in (("V_town2b", 4.9), ("V_bus2", 4.5), ("V_bus1", 4), ("V_landrukb", 6.5)):
    p = [p for p in shots.L if getattr(p.view, "name", 0) == name][0]
    v = p.view
    d = p.t1 - p.t0
    S = v.scenario()
    N = S["camera"][-1][0]
    F = bare._sequence(name)
    l = []
    A = []
    B = []
    tt = time.time()
    for k in range(12):
        t = t0 + k / 30
        y = flight._rhythm(name, (t - 0.25) / (d - 0.5)) * N
        i = int(y)
        f = y - i
        a = v.background(y / 30, 1920, 1080)
        A.append(sharpness(a))
        B.append(sharpness(cv2.addWeighted(cv2.imread(F[i]), 1 - f, cv2.imread(F[i + 1]), f, 0)))
        if k in (3, 4, 5):
            l.append(cv2.resize(a[300:1080], (800, 325)))
    R.append(np.hstack(l))
    print(name, "new", np.round(np.array(A) / max(A), 2), "old", np.round(np.array(B) / max(B), 2), round(time.time() - tt, 1), "s")
cv2.imwrite("work/t/review/n6.jpg", np.vstack(R))
