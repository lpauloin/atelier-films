"""contact sheet of a prayer-wheel scene: test frames + the photo laid on it"""

import sys, glob, cv2, json, numpy as np

sys.path[:0] = [".", "work/t"]
from shots import L
from atelier.terrain.scroll import Scroll

n, old, folder = sys.argv[1:4]
k = next(i for i, p in enumerate(L) if getattr(p.view, "name", "") in (old, n))
r = Scroll(n)
r.link_shots(L[k - 1], L[k], L[k + 1])
N = len(r.scenario()["camera"]) - 1
W, H = 640, 360
R = []
for f in sorted(glob.glob(folder + "/i*.jpg")):
    i = int(f[-8:-4])
    a = cv2.resize(cv2.imread(f), (W, H))
    r.background = lambda x, W, H: a.copy()
    o = r.image(0.25 + min(1, i / N) * 6, 6.5, W, H)
    cv2.putText(o, f"{n} {i}/{N}", (8, 24), 0, 0.7, (0, 255, 255), 2)
    R.append(o)
while len(R) % 3:
    R.append(np.zeros_like(R[0]))
cv2.imwrite(f"work/t/vr_{n}.jpg", np.vstack([np.hstack(R[i : i + 3]) for i in range(0, len(R), 3)]))
