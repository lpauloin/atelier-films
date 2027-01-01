"""contact sheet of a flight: test frames + path + neighbouring photos"""

import sys, glob, cv2, json, numpy as np

sys.path[:0] = [".", "work/t"]
from atelier import project
from atelier.terrain.flight import Flight, draw_panel

n = sys.argv[1]
T = Flight(n)
S = T.scenario()
R = []
n0 = S.get("frame_range", [0])[0]
for f in sorted(glob.glob(f"work/t/{n}/i*.jpg")):
    i = int(f[-8:-4])
    o = T.draw(cv2.resize(cv2.imread(f), (960, 540), interpolation=2), i, 960, 540, S)
    cv2.putText(o, f"{n} {i}", (8, 30), 0, 0.8, (0, 255, 255), 2)
    R.append(cv2.resize(o, (640, 360), interpolation=3))
while len(R) % 3:
    R.append(R[0] * 0)
cv2.imwrite(f"work/t/vv_{n}.jpg", np.vstack([np.hstack(R[i : i + 3]) for i in range(0, len(R), 3)]))
